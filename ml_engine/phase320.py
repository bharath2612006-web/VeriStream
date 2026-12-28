"""Phase 3.20: the frozen average of Phase 3.9 and the fine-tuned GenD model, tested once on DeepFakeDetection.

python phase320.py run DATA OUT     score the Phase 3.18 sample (resumable)
python phase320.py merge OUT        report against Phase 3.9 on the same clips
python phase320.py bench DATA OUT   the same rule on the 1,618 reused Phase 3.10 clips (resumable)

VS_DEVICE=cuda scores on the GPU in full precision. The default is the CPU.

SCALE39, SCALE_CLIP and CUTOFF were fixed on the Phase 3.19 development clips before this file read a test clip.
"""
import csv
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

A = Path("artifacts/ffpp")
DEVICE = os.getenv("VS_DEVICE","cpu")
GEND = "d76f0bdfd74a29fe1b1c1b84a80ac92486993e426878e8c7a3944281fbb96833"
TUNED = "85f03b73f3d87cbd9990ccfd4d07a7c3170a15c80952902d03fae873995947ce"
SCALE39, SCALE_CLIP, CUTOFF, OLD_CUTOFF = 8.0, 2.8, 0.45, 0.48
FIELDS = ["path","label","actor","scene","margin39","margin_clip","face_frames","sha256"]


def fuse(margin39, margin_clip):
    return margin39/SCALE39+margin_clip/SCALE_CLIP


def decisions(r):
    """Manipulated verdicts of Phase 3.9 alone and of the frozen average."""
    return r["margin39"]>=math.log(OLD_CUTOFF/(1-OLD_CUTOFF)), fuse(r["margin39"],r["margin_clip"])>=CUTOFF


def rates(rows, which):
    flagged = {y:[decisions(r)[which] for r in rows if r["label"]==y] for y in (0,1)}
    caught, false = (sum(flagged[y])/len(flagged[y]) for y in (1,0))
    return dict(caught=caught,flagged_real=false,balanced_accuracy=(caught+1-false)/2,
                accuracy=(sum(flagged[1])+len(flagged[0])-sum(flagged[0]))/len(rows),
                counts=dict(caught=[sum(flagged[1]),len(flagged[1])],flagged_real=[sum(flagged[0]),len(flagged[0])]))


def auc(rows, score):
    pos, neg = ([score(r) for r in rows if r["label"]==y] for y in (1,0))
    return sum((p>n)+.5*(p==n) for p in pos for n in neg)/(len(pos)*len(neg))


def report(rows, draws=1000):
    """Both models at their frozen cutoffs, with paired intervals that resample actors."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["actor"]].append(r)
    rng, names, deltas = random.Random(320), sorted(groups), defaultdict(list)
    for _ in range(draws):
        sample = [r for n in rng.choices(names,k=len(names)) for r in groups[n]]
        if len({r["label"] for r in sample})==2:
            old, new = rates(sample,0), rates(sample,1)
            for k in ("caught","flagged_real","balanced_accuracy"):
                deltas[k].append(new[k]-old[k])
    change = {k:[sorted(v)[int(len(v)*q)] for q in (.025,.975)] for k,v in deltas.items()}
    return dict(clips=len(rows),cutoff=CUTOFF,
                phase39=dict(rates(rows,0),roc_auc=auc(rows,lambda r:r["margin39"])),
                fine_tuned_auc=auc(rows,lambda r:r["margin_clip"]),
                average=dict(rates(rows,1),roc_auc=auc(rows,lambda r:fuse(r["margin39"],r["margin_clip"]))),
                change_95=change)


def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def models():
    import torch
    from safetensors.torch import load_file
    from torchvision.models import efficientnet_b0
    from clip_detector import ClipDetector, published_state
    from phase31 import verify
    from phase310 import NEW
    verify(A/"phase39-selected.pt",NEW)
    if digest(A/"gend/model.safetensors")!=GEND or digest(A/"phase319/kaggle/phase319-selected.pt")!=TUNED:
        raise ValueError("Checkpoint mismatch")
    old = efficientnet_b0(weights=None,num_classes=2)
    old.load_state_dict(torch.load(A/"phase39-selected.pt",map_location="cpu",weights_only=True)["model"])
    new = ClipDetector()
    new.load_state_dict(published_state(load_file(A/"gend/model.safetensors")))
    state = torch.load(A/"phase319/kaggle/phase319-selected.pt",map_location="cpu",weights_only=True)["model"]
    if set(state)!=set(new.tune_norms()):
        raise ValueError("Unexpected fine-tuned file")
    new.load_state_dict(state,strict=False)
    return old.eval().to(DEVICE,memory_format=torch.channels_last), new.eval().to(DEVICE)


def margins(old, new, frames):
    """Phase 3.9 averages frame logits. The CLIP model averages frame probabilities."""
    import torch
    from clip_detector import clip_input
    from video_baseline import model_input
    logits = old(model_input(torch.from_numpy(frames).permute(0,3,1,2),DEVICE)).mean(0)
    p = new(clip_input(frames,DEVICE)).softmax(1)[:,1].mean().clamp(1e-6,1-1e-6)
    return (logits[1]-logits[0]).item(), torch.logit(p).item()


def score(rows, load, target, fields=FIELDS):
    """Append both margins for every row. load(row) returns eight crops, the face count and the file hash."""
    import cv2
    import torch
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    old, new = models()
    fresh = not target.is_file()
    start = time.time()
    # One worker decodes the next clip while the current one is scored.
    with ThreadPoolExecutor(1) as pool, torch.inference_mode(), target.open("a",newline="") as f:
        w = csv.DictWriter(f,fields,extrasaction="ignore")
        if fresh:
            w.writeheader()
        following = pool.submit(load,rows[0]) if rows else None
        for i,r in enumerate(rows):
            frames, faces, sha = following.result()
            following = pool.submit(load,rows[i+1]) if i+1<len(rows) else None
            a, b = margins(old,new,frames)
            if not (math.isfinite(a) and math.isfinite(b)):
                raise ValueError("Invalid score: "+r["path"])
            w.writerow(dict(r,margin39=a,margin_clip=b,face_frames=faces,sha256=sha))
            f.flush()
            if (i+1)%20==0:
                print(i+1,len(rows),round(time.time()-start),flush=True)


def finished(target, key):
    if not target.is_file():
        return set()
    with target.open(newline="") as f:
        return {key(r) for r in csv.DictReader(f)}


def shuffled(rows):
    """Hash order, so an unfinished run is a random part of the sample."""
    return sorted(rows,key=lambda r:hashlib.sha256(r["path"].encode()).hexdigest())


def cropper():
    from face_crop import FaceCrop
    from phase31 import DETECTOR, verify
    verify(A/"yunet.onnx",DETECTOR)
    return FaceCrop(A/"yunet.onnx")


def run(data, out):
    from phase31 import eight
    from phase318 import TOO_SHORT, load_listing
    crop = cropper()
    out.mkdir(parents=True,exist_ok=True)
    target = out/"scores.csv"
    done = finished(target,lambda r:r["path"])

    def load(r):
        before = crop.hits
        frames = eight(data/r["path"],crop)
        return frames, crop.hits-before, digest(data/r["path"])
    score(shuffled(r for r in load_listing(data) if r["path"] not in TOO_SHORT|done),load,target)


def bench(data, out):
    """Reused FaceForensics++, Celeb-DF v2 and DFDC sample test clips, checked against the Phase 3.10 hashes."""
    from phase31 import eight
    crop = cropper()
    archives = dict(ffpp=A/"phase23-test.zip",celeb=data/"Celeb-DF-v2.zip",dfdc=data/"DFDC/train_sample_videos.zip")
    out.mkdir(parents=True,exist_ok=True)
    target = out/"bench.csv"
    done = finished(target,lambda r:(r["source"],r["path"]))
    rows = []
    for source in archives:
        with (A/f"phase310-results/{source}.csv").open(newline="") as f:
            rows += [dict(source=source,path=r["path"],label=int(r["label"]),expected=r["sha256"],prior=float(r["phase39"])) for r in csv.DictReader(f)]
    opened = {s:zipfile.ZipFile(p) for s,p in archives.items()}

    def load(r):
        blob = opened[r["source"]].read(r["path"])
        sha = hashlib.sha256(blob).hexdigest()
        if sha!=r["expected"]:
            raise ValueError("Changed clip: "+r["path"])
        before = crop.hits
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp)/"video.mp4"
            video.write_bytes(blob)
            frames = eight(video,crop)
        return frames, crop.hits-before, sha
    fields = ["source","path","label","prior","margin39","margin_clip","face_frames","sha256"]
    score(shuffled(r for r in rows if (r["source"],r["path"]) not in done),load,target,fields)
    with target.open(newline="") as f:
        scored = [dict(r,label=int(r["label"]),**{k:float(r[k]) for k in ("prior","margin39","margin_clip")}) for r in csv.DictReader(f)]
    if len(scored)!=len(rows) or len({(r["source"],r["path"]) for r in scored})!=len(rows):
        raise ValueError("Incomplete or duplicated results")
    result = dict(cutoff=CUTOFF,device=DEVICE,max_phase39_drift=max(abs(1/(1+math.exp(-r["margin39"]))-r["prior"]) for r in scored),
                  changed_phase39_verdicts=sum((r["prior"]>=OLD_CUTOFF)!=decisions(r)[0] for r in scored))
    for name,part in [("pooled",scored),*((s,[r for r in scored if r["source"]==s]) for s in archives)]:
        result[name] = dict(clips=len(part),phase39=dict(rates(part,0),roc_auc=auc(part,lambda r:r["margin39"])),
                            fine_tuned_auc=auc(part,lambda r:r["margin_clip"]),
                            average=dict(rates(part,1),roc_auc=auc(part,lambda r:fuse(r["margin39"],r["margin_clip"]))))
    (out/"bench.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result,indent=2))


def merge(out):
    from phase318 import FAKE, REAL, REPEATS, TOO_SHORT
    with (out/"scores.csv").open() as f:
        rows = [dict(r,label=int(r["label"]),margin39=float(r["margin39"]),margin_clip=float(r["margin_clip"])) for r in csv.DictReader(f)]
    expected = REAL+FAKE-len(TOO_SHORT)
    if len(rows)!=expected or len({r["path"] for r in rows})!=expected:
        raise ValueError("Incomplete or duplicated results")
    unique = {}
    for r in sorted(rows,key=lambda r:r["path"]):
        unique.setdefault(r["sha256"],r)
    if len(unique)!=expected-REPEATS:
        raise ValueError("Unexpected duplicate files")
    result = report(list(unique.values()))
    (out/"test.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


if __name__=="__main__":
    command, *paths = map(str,sys.argv[1:])
    if command=="run":
        run(Path(paths[0]),Path(paths[1]))
    elif command=="bench":
        bench(Path(paths[0]),Path(paths[1]))
    elif command=="merge":
        print(json.dumps(merge(Path(paths[0])),indent=2))
