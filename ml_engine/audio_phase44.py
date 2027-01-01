"""Phase 4.4: train part of the XLS-R speech model itself, on a Kaggle GPU.

python audio_phase44.py pack AUDIO CACHE OUT    write the private Kaggle upload: clips.bin, clips.csv and head.pt
python audio_phase44.py notebook                write Phase44-Kaggle.ipynb from this file and the ones it uses
python audio_phase44.py rehearse INPUT XLSR OUT    a few steps of everything, to catch faults early
python audio_phase44.py fit INPUT XLSR OUT      run on Kaggle by the notebook

Only training and tuning clips are packed, never a test clip. Training starts from the published XLS-R weights and the
classifier of Phase 4.3, so epoch 0 is the starting point to beat. The recipe full trains every transformer layer slowly.
Training only layer normalization and the classifier did not beat the starting point, see the README. The score and the
limit on flagged real speech are those of Phase 4.3.
"""
import csv
import hashlib
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import torch
from torch import nn

import audio_detector as d
import audio_features as f
import audio_phase43 as q

TRAIN = ("train","itw-tune","mlaad-train","asv5-train","libri-train","arctic-train")
TUNE = ("mlaad-tune","asv5-tune","libri-tune","arctic-tune")
FIELDS = ("set","path","label","speaker","system","offset","size")
MOST, KEEP = 8000, 5*f.RATE    # Clips of each older collection, and samples kept of a training clip.
RECIPES = dict(full=1e-5)
EPOCHS, STEPS, BATCH, HEAD_LR = 6, 500, 32, 1e-4
SCORING, EVERY = 16, 1    # Clips scored at once, and every how many tuning clips to use.
MODULES = ("audio_sources","audio_features","audio_detector","audio_phase42","audio_phase43","audio_phase44")


def flac(x):
    data = io.BytesIO()
    with av.open(data,"w",format="flac") as out:
        stream = out.add_stream("flac",rate=f.RATE,layout="mono")
        stream.format = "s16"
        frame = av.AudioFrame.from_ndarray(np.round(np.clip(x,-1,1)*32767).astype(np.int16)[None],format="s16",layout="mono")
        frame.sample_rate = f.RATE
        out.mux(stream.encode(frame))
        out.mux(stream.encode(None))
    return data.getvalue()


def middle(x, most):
    start = max(0,(len(x)-most)//2)
    return x[start:start+most]


def group(row):
    return row["system"].strip("-") or row["speaker"]


def chosen(items):
    """Every clip of a small set. Of a large one, half real and half fake, spread evenly over groups in a fixed hash order."""
    if len(items)<=2*MOST:
        return items
    result = []
    for label in (0,1):
        count, ranked = {}, []
        for r in sorted((r for r in items if r["label"]==label),key=lambda r:hashlib.sha256(r["path"].encode()).digest()):
            count[group(r)] = count.get(group(r),0)+1
            ranked.append((count[group(r)],r["path"],r))
        result += [r for *_,r in sorted(ranked,key=lambda v:v[:2])[:MOST//2]]
    return sorted(result,key=lambda r:r["path"])


def pack(audio, cache, out):
    out.mkdir(parents=True,exist_ok=True)
    state = torch.load(cache/"phase43/candidate-real.pt",map_location="cpu",weights_only=True)
    report = json.loads((cache/"phase43/tune.json").read_text())
    torch.save(dict(head=state["models"][0],most=report["4.2"]["mean_flagged"]),out/"head.pt")
    offset, start = 0, time.time()
    with (out/"clips.bin").open("wb") as data, (out/"clips.csv").open("w",newline="",encoding="utf8") as table, ThreadPoolExecutor(4) as pool:
        w = csv.DictWriter(table,FIELDS)
        w.writeheader()
        for name in TRAIN+TUNE:
            archive, items = f.rows(audio,name)
            if name in TRAIN:
                items = chosen(items)
            most = KEEP if name in TRAIN else f.SAMPLES
            convert = lambda blob:flac(middle(f.decode(blob),most))
            for a in range(0,len(items),64):
                part = items[a:a+64]
                # Archive reads stay on this thread.
                for r,blob in zip(part,pool.map(convert,[archive.read(r["path"]) for r in part]),strict=True):
                    data.write(blob)
                    w.writerow(dict(r,set=name,offset=offset,size=len(blob)))
                    offset += len(blob)
            print(name,len(items),"clips",offset>>20,"MB so far",round(time.time()-start),"s",flush=True)


class Clips(torch.utils.data.Dataset):
    """Items are (row, position in its set or a seed, altered, random window)."""
    def __init__(self, path, rows, items):
        self.path, self.rows, self.items = str(path), rows, items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        n, seed, altered, moving = self.items[k]
        with open(self.path,"rb") as file:
            file.seek(int(self.rows[n]["offset"]))
            x = f.decode(file.read(int(self.rows[n]["size"])))
        x = f.window(x,np.random.default_rng([41,seed]) if moving else None)
        # The same recipe and seeds as the cached altered tuning sets.
        return torch.from_numpy(f.augment(f.balance(x,[43,seed]),[42,seed]) if altered else x), float(self.rows[n]["label"])


def draw(rows, count, rng):
    """Half real and half fake. Sources count equally, and large groups are weighted down as in Phase 4.1."""
    pools = {0:[],1:[]}
    sets, labels = np.array([r["set"] for r in rows]), np.array([int(r["label"]) for r in rows])
    groups = np.array([group(r) for r in rows])
    for name in TRAIN:
        for label in (0,1):
            index = np.flatnonzero((sets==name)&(labels==label))
            if len(index):
                _, inverse, sizes = np.unique(groups[index],return_inverse=True,return_counts=True)
                weight = 1/np.sqrt(sizes[inverse])
                pools[label].append((index,weight/weight.sum()))
    parts = []
    for label in (0,1):
        source = rng.integers(len(pools[label]),size=count//2)
        parts.append(np.zeros(count//2,int))
        for s,(index,p) in enumerate(pools[label]):
            parts[label][source==s] = rng.choice(index,int((source==s).sum()),p=p)
    order = np.stack(parts,1).reshape(-1)    # Alternates real and fake, so every batch is balanced.
    return [(int(n),int(rng.integers(1<<31)),bool(rng.random()<.5),True) for n in order]


def exact(run):
    """Full precision inside mixed precision. Half precision convolutions return NaN on GTX 16 cards."""
    def forward(x):
        with torch.autocast(x.device.type,enabled=False):
            return run(x.float())
    return forward


class Listener(nn.Module):
    """XLS-R and the classifier in one network. XLS-R stays without dropout."""
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder, self.head = encoder, d.Detector(head["mean"],head["std"])
        self.head.load_state_dict(head)
        for part in (encoder.feature_extractor,encoder.encoder.pos_conv_embed):
            part.forward = exact(part.forward)

    def forward(self, x):
        x = (x-x.mean(1,keepdim=True))/(x.var(1,keepdim=True,unbiased=False)+1e-7).sqrt()
        return self.head(torch.stack([h.float().mean(1) for h in self.encoder(x,output_hidden_states=True).hidden_states],1))

    def trainable(self):
        """Turns on the transformer layers and the classifier and returns their names."""
        self.requires_grad_(False)
        self.head.requires_grad_(True)
        for name,module in self.encoder.encoder.named_modules():
            if name.startswith("layers.") or isinstance(module,nn.LayerNorm):
                module.requires_grad_(True)
        return {n for n,p in self.named_parameters() if p.requires_grad}


def workers():
    return min(4,os.cpu_count() or 1)


def cast(device):
    return torch.autocast(device,dtype=torch.float16,enabled=device=="cuda")


@torch.inference_mode()
def tuning_scores(model, path, rows, device):
    model.eval()
    if device=="cuda":
        torch.cuda.empty_cache()    # Training leaves its memory in pieces.
    result = {}
    for name in TUNE:
        index = [n for n,r in enumerate(rows) if r["set"]==name][::EVERY]
        for view in ("","-aug"):
            loader = torch.utils.data.DataLoader(Clips(path,rows,[(n,i,bool(view),False) for i,n in enumerate(index)]),SCORING,num_workers=workers())
            s = []
            for x,_ in loader:
                with cast(device):
                    s.append(model(x.to(device)).float().cpu())
            s = torch.cat(s).numpy()
            if not np.isfinite(s).all():
                raise ValueError("Invalid scores")
            result[name+view] = [rows[n] for n in index], s
    return result


def fit(folder, xlsr, out, device="cuda", seed=1):
    out.mkdir(parents=True,exist_ok=True)
    with (folder/"clips.csv").open(newline="",encoding="utf8") as file:
        rows = list(csv.DictReader(file))
    path, start = folder/"clips.bin", torch.load(folder/"head.pt",map_location="cpu",weights_only=True)
    if path.stat().st_size!=int(rows[-1]["offset"])+int(rows[-1]["size"]):
        raise ValueError("clips.bin is incomplete. Upload it again.")
    history = {}
    for recipe,rate in RECIPES.items():
        torch.manual_seed(seed)
        rng, model = np.random.default_rng(seed), Listener(f.encoder(xlsr),start["head"]).to(device)
        names, best = model.trainable(), -1
        groups = [dict(params=[p for n,p in model.named_parameters() if n in names and n.startswith("head.")==head],lr=lr) for head,lr in ((False,rate),(True,HEAD_LR))]
        opt = torch.optim.AdamW(groups,weight_decay=.01)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt,[rate,HEAD_LR],total_steps=EPOCHS*STEPS,pct_start=.1)
        scaler = torch.amp.GradScaler(device,enabled=device=="cuda")
        print(recipe,sum(p.numel() for g in groups for p in g["params"]),"trainable values",flush=True)
        for epoch in range(EPOCHS+1):
            clock, losses = time.time(), []
            if epoch:
                model.head.train()
                for x,y in torch.utils.data.DataLoader(Clips(path,rows,draw(rows,BATCH*STEPS,rng)),BATCH,num_workers=workers()):
                    with cast(device):
                        logits = model(x.to(device))
                    loss = nn.functional.binary_cross_entropy_with_logits(logits.float(),y.float().to(device))
                    if not torch.isfinite(loss):
                        raise ValueError("Training diverged")
                    opt.zero_grad()
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]],1.)
                    scaler.step(opt)
                    scaler.update()
                    plan.step()
                    losses.append(loss.item())
                opt.zero_grad()
            scored = tuning_scores(model,path,rows,device)
            np.savez(out/f"scores-{recipe}-{epoch}.npz",**{n:s for n,(_,s) in scored.items()})
            report = q.measure(scored,q.cutoff(scored,start["most"]))
            history.setdefault(recipe,[]).append(dict(report,epoch=epoch,loss=float(np.mean(losses)) if losses else None))
            q.show(f"{recipe} epoch {epoch} {time.time()-clock:.0f}s loss {np.mean(losses) if losses else 0:.4f}",report)
            (out/"metrics.json").write_text(json.dumps(history,indent=2))
            if report["score"]>best:
                best = report["score"]
                # Half precision keeps the download small. Unchanged XLS-R weights are left out.
                state = {n:(v.half() if n.startswith("encoder.") else v).cpu() for n,v in model.state_dict().items() if n in names or n.startswith("head.")}
                torch.save(dict(recipe=recipe,epoch=epoch,cutoff=report["cutoff"],state=state),out/f"best-{recipe}.pt")
        del model, opt, groups, scaler, plan
        torch.cuda.empty_cache()


def rehearse(*paths):
    """The whole pipeline in about two minutes. Its scores mean nothing."""
    global EPOCHS, STEPS, EVERY
    full = EPOCHS, STEPS, EVERY
    EPOCHS, STEPS, EVERY = 2, 8, 40
    try:
        fit(*paths)
    finally:
        EPOCHS, STEPS, EVERY = full
    if torch.cuda.is_available():
        print("Rehearsal passed, most GPU memory reserved %.1f GB"%(torch.cuda.max_memory_reserved()/2**30),flush=True)


INTRO = """# VeriStream Phase 4.4 | Fine-tune the speech model for fake voices

Keep this notebook and its input private: some clips may only be used non-commercially.

1. **Add Input**: the private dataset that holds `clips.bin`, `clips.csv` and `head.pt`.
2. Select a **GPU T4** and turn **Internet on**. The notebook downloads the published XLS-R 300M weights (1.27 GB, Apache 2.0) and checks their SHA-256.
3. **Save Version**, then **Save & Run All**.

No test clips are included. The results are tuning results, and the chosen model still needs a separate test."""
SETUP = """import subprocess, sys
from pathlib import Path
import torch
# A fixed version, because av 19.2.0 fails on some MP3 and AAC clips.
subprocess.check_call([sys.executable,"-m","pip","install","-q","av==19.0.2"])
if not torch.cuda.is_available():
    raise RuntimeError("Enable a Kaggle GPU accelerator")
found = list(Path("/kaggle/input").rglob("clips.bin"))
if len(found)!=1:
    raise ValueError(f"Expected one clips.bin, found {len(found)}. Attach the private dataset.")
xlsr = Path("/tmp/audio/xls-r-300m")
xlsr.mkdir(parents=True,exist_ok=True)
for name in ("config.json","pytorch_model.bin"):
    if not (xlsr/name).exists():
        torch.hub.download_url_to_file(f"https://huggingface.co/facebook/wav2vec2-xls-r-300m/resolve/main/{name}",str(xlsr/name),progress=False)
print(torch.cuda.get_device_name(),found[0].parent)"""
RUN = """import os

def go(command, out):
    env = dict(os.environ,PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    with subprocess.Popen([sys.executable,"-u","/tmp/code/audio_phase44.py",command,str(found[0].parent),"/tmp/audio",out],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env) as run:
        for line in run.stdout:
            print(line,end="",flush=True)
    if run.returncode:
        raise RuntimeError(f"{command} failed, see the lines above")

go("rehearse","/tmp/rehearsal")"""
TRAIN_ALL = 'go("fit","/kaggle/working/phase44")'
OUTRO = """## Save your results

Download the `phase44` folder: `best-full.pt`, `metrics.json` and the `scores-*.npz` files."""


def cells():
    here = Path(__file__).parent
    code = [("code",f"%%writefile /tmp/code/{m}.py\n"+(here/f"{m}.py").read_text(encoding="utf8")) for m in MODULES]
    return [("markdown",INTRO),("code",SETUP),("markdown","## Project code\n\nWritten by `python audio_phase44.py notebook`. Do not edit it here."),
            ("code","!mkdir -p /tmp/code"),*code,("markdown","## Rehearsal\n\nA few steps of everything. A fault shows up here within minutes. Ignore its scores."),("code",RUN),
            ("markdown","## Training\n\nEpoch 0 is the starting point to beat."),("code",TRAIN_ALL),("markdown",OUTRO)]


def notebook(path=None):
    result = []
    for n,(kind,text) in enumerate(cells()):
        cell = dict(cell_type=kind,id=f"cell-{n}",metadata={},source=text.splitlines(True))
        result.append(dict(cell,execution_count=None,outputs=[]) if kind=="code" else cell)
    meta = dict(kernelspec=dict(name="python3",display_name="Python 3",language="python"),accelerator="GPU")
    path = path or Path(__file__).with_name("Phase44-Kaggle.ipynb")
    path.write_text(json.dumps(dict(cells=result,metadata=meta,nbformat=4,nbformat_minor=5),indent=1,ensure_ascii=False)+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    command, *rest = sys.argv[1:]
    dict(pack=pack,notebook=notebook,rehearse=rehearse,fit=fit)[command](*map(Path,rest))
