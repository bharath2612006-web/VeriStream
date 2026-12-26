"""Score cached Phase 3.19 development crops with the published GenD (CLIP) weights.

python phase319_clip_score.py WEIGHTS OUT [TUNED]   TUNED: phase319-selected.pt from Kaggle
All 426 genuine clips and every second validation fake, chosen by sorted path. No test clips. Resumes from OUT.
The published model was trained on FaceForensics++, so its FaceForensics++ validation results are not independent.
"""
import csv
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from clip_detector import ClipDetector, clip_input, published_state

CACHE = Path("artifacts/ffpp/phase319/cache")
SHA256 = "d76f0bdfd74a29fe1b1c1b84a80ac92486993e426878e8c7a3944281fbb96833"
FIELDS = ["source","path","split","label","ok","side","faces","sharp","luma","score","margin"]


def main(weights, out, tuned=None):
    with open(weights,"rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA256:
            raise ValueError("Checksum mismatch")
    torch.set_num_threads(4)
    model = ClipDetector()
    model.load_state_dict(published_state(load_file(weights)))
    if tuned:
        state = torch.load(tuned,map_location="cpu",weights_only=True)
        if state["base"]!=SHA256 or set(state["model"])!=set(model.tune_norms()):
            raise ValueError("Unexpected fine-tuned file")
        model.load_state_dict(state["model"],strict=False)
    model.eval()
    rows = []
    for s in range(4):
        x = np.load(CACHE/f"x{s}.npy",mmap_mode="r")
        with (CACHE/f"rows{s}.csv").open() as f:
            rows += [dict(r,x=x,i=i) for i,r in enumerate(csv.DictReader(f)) if r["split"]!="train" and r["ok"]=="1"]
    real = [r for r in rows if r["label"]=="0"]
    fake = sorted((r for r in rows if r["label"]=="1"),key=lambda r:(r["source"],r["path"]))[::2]
    # Interleaved so that a partial run is still readable.
    todo = sorted(real+fake,key=lambda r:hashlib.sha256(r["path"].encode()).hexdigest())
    out = Path(out)
    done = {(r["source"],r["path"]) for r in csv.DictReader(out.open())} if out.is_file() else set()
    start = time.time()
    with out.open("a",newline="") as f, torch.inference_mode():
        w = csv.DictWriter(f,FIELDS,extrasaction="ignore")
        if not done:
            w.writeheader()
        for n,r in enumerate(todo,1):
            if (r["source"],r["path"]) in done:
                continue
            logits = model(clip_input(np.array(r["x"][r["i"]])))
            # Mean frame probability, as published. The margin is the logit of that mean.
            p = logits.softmax(1)[:,1].mean().clamp(1e-6,1-1e-6)
            w.writerow(dict(r,score=p.item(),margin=torch.logit(p).item()))
            f.flush()
            if n%25==0:
                print(n,len(todo),round(time.time()-start),flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
