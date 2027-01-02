"""Phase 4.6: keep what Phase 4.5 learned without losing what the Phase 4.4 model knew.

python audio_phase46.py notebook                write Phase46-Kaggle.ipynb from this file and the ones it uses
python audio_phase46.py rehearse INPUT XLSR OUT    a few steps of everything, to catch faults early
python audio_phase46.py fit INPUT XLSR OUT      run on Kaggle by the notebook

Uses the Phase 4.5 upload as it is. Every epoch of Phase 4.5 scored below its start: RADAR got better but the English
voice tools got worse. So this phase trains more gently, and also mixes the weights of the trained model with those of
the start. The mix with the best tuning score is saved, and epoch 0 is still the starting point to beat.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import audio_features as f
import audio_phase43 as q
import audio_phase44 as r
import audio_phase45 as v

# Learning rates of XLS-R and the classifier, epochs, epochs to score, and shares of the trained weights to score.
PLANS = dict(gentle=(3e-6,3e-5,4,(2,4),(.5,1.)),full=(1e-5,1e-4,6,(5,6),(.25,.5,.75)))
MODULES = (*v.MODULES,"audio_phase46")


@torch.no_grad()
def mix(model, start, trained, share):
    for n,p in model.named_parameters():
        if n in start:
            p.copy_(start[n]+share*(trained[n]-start[n]))


def copy(model, names):
    return {n:p.detach().to("cpu",copy=True) for n,p in model.named_parameters() if n in names}    # Off the graphics card.


def train(model, opt, plan, scaler, loader, device):
    model.head.train()
    losses = []
    for x,y in loader:
        with r.cast(device):
            logits = model(x.to(device))
        loss = nn.functional.binary_cross_entropy_with_logits(logits.float(),y.float().to(device))
        if not torch.isfinite(loss):
            raise ValueError("Training diverged")
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]],1.)
        scaler.step(opt)
        scaler.update()
        plan.step()
        losses.append(loss.item())
    opt.zero_grad()
    return float(np.mean(losses))


def run(folder, xlsr, out, device, seed=1):
    out.mkdir(parents=True,exist_ok=True)
    with (folder/"clips.csv").open(newline="",encoding="utf8") as file:
        rows = list(csv.DictReader(file))
    path, given = folder/"clips.bin", torch.load(folder/"head.pt",map_location="cpu",weights_only=True)
    if path.stat().st_size!=int(rows[-1]["offset"])+int(rows[-1]["size"]):
        raise ValueError("clips.bin is incomplete. Upload it again.")
    history, best, first = [], -1, None

    def check(model, names, plan, epoch, share, loss):
        nonlocal best, first
        clock, scored = time.time(), r.tuning_scores(model,path,rows,device)
        np.savez(out/f"scores-{plan}-{epoch}-{share}.npz",**{n:s for n,(_,s) in scored.items()})
        report = q.measure(scored,q.cutoff(scored,given["most"]))
        history.append(dict(report,plan=plan,epoch=epoch,share=share,loss=loss))
        (out/"metrics.json").write_text(json.dumps(history,indent=2))
        q.show(f"{plan} epoch {epoch} share {share} scored in {time.time()-clock:.0f}s",report)
        first = report["score"] if first is None else first
        if report["score"]>best:
            best = report["score"]
            state = {n:(x.half() if n.startswith("encoder.") else x).cpu() for n,x in model.state_dict().items() if n in names or n.startswith("head.")}
            torch.save(dict(recipe=plan,epoch=epoch,share=share,cutoff=report["cutoff"],state=state),out/"best-full.pt")

    for name,(rate,head_rate,epochs,scoring,shares) in PLANS.items():
        torch.manual_seed(seed)
        rng, model = np.random.default_rng(seed), r.Listener(f.encoder(xlsr),given["head"]).to(device)
        names = model.trainable()
        start = copy(model,names)
        if first is None:
            check(model,names,"start",0,0.,None)
        groups = [dict(params=[p for n,p in model.named_parameters() if n in names and n.startswith("head.")==head],lr=lr) for head,lr in ((False,rate),(True,head_rate))]
        opt = torch.optim.AdamW(groups,weight_decay=.01)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt,[rate,head_rate],total_steps=epochs*r.STEPS,pct_start=.1)
        scaler = torch.amp.GradScaler(device,enabled=device=="cuda")
        for epoch in range(1,epochs+1):
            clock = time.time()
            loss = train(model,opt,plan,scaler,torch.utils.data.DataLoader(r.Clips(path,rows,r.draw(rows,r.BATCH*r.STEPS,rng)),r.BATCH,num_workers=r.workers()),device)
            print(f"{name} epoch {epoch} trained in {time.time()-clock:.0f}s loss {loss:.4f}",flush=True)
            if epoch in scoring:
                trained = copy(model,names)
                for share in shares:
                    mix(model,start,trained,share)
                    check(model,names,name,epoch,share,loss)
                mix(model,start,trained,1.)
                del trained
        del model, opt, groups, scaler, plan, start
        if device=="cuda":
            torch.cuda.empty_cache()
    print(f"Start {first:.4f}, best {best:.4f}:","better than the start" if best>first else "nothing beat the start",flush=True)


def fit(folder, xlsr, out, device="cuda"):
    with v.settings(v.start(folder)):
        run(folder,xlsr,out,device)


def rehearse(folder, xlsr, out, device="cuda"):
    """Every step of both plans on few clips. Its scores mean nothing."""
    full = r.STEPS, r.EVERY
    r.STEPS, r.EVERY = 8, 40
    try:
        fit(folder,xlsr,out,device)
    finally:
        r.STEPS, r.EVERY = full
    if torch.cuda.is_available():
        print("Rehearsal passed, most GPU memory reserved %.1f GB"%(torch.cuda.max_memory_reserved()/2**30),flush=True)


PLAIN_CELLS = v.cells


def cells():
    text = lambda t:t.replace("audio_phase45","audio_phase46").replace("phase45","phase46").replace("Phase 4.5","Phase 4.6")
    plain = [(k,t) for k,t in PLAIN_CELLS() if not t.startswith("%%writefile")]
    at = next(n for n,(_,t) in enumerate(plain) if t.startswith("!mkdir"))+1
    code = [("code",f"%%writefile /tmp/code/{m}.py\n"+Path(__file__).with_name(f"{m}.py").read_text(encoding="utf8")) for m in MODULES]
    plain = [(k,text(t).replace("Remove the Phase 4.4 dataset","It is the same dataset as for Phase 4.5. Remove the Phase 4.4 dataset")) for k,t in plain]
    return plain[:at]+code+plain[at:]


def notebook():
    old, r.cells = r.cells, cells
    try:
        r.notebook(Path(__file__).with_name("Phase46-Kaggle.ipynb"))
    finally:
        r.cells = old


if __name__=="__main__":
    command, *rest = sys.argv[1:]
    dict(notebook=notebook,rehearse=rehearse,fit=fit)[command](*map(Path,rest))
