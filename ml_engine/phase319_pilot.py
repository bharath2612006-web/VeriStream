"""Small CPU pilot of the Phase 3.19 recipe on cached crops. Not a benchmark.

python phase319_pilot.py NAME ARM MINUTES   ARM: plain (Phase 3.9 style labels only) or blend
Trains on the training clips only. The unused YouTube clips stay unseen, as unfamiliar genuine footage.
"""
import csv
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models import efficientnet_b0

from self_blend import degrade, self_blend
from video_baseline import model_input

A = Path("artifacts/ffpp")
OUT = A/"phase319"


def load():
    rows, pixels = [], []
    for s in range(4):
        x = np.load(OUT/f"cache/x{s}.npy",mmap_mode="r")
        with (OUT/f"cache/rows{s}.csv").open() as f:
            for i,r in enumerate(csv.DictReader(f)):
                if r["ok"]=="1":
                    marks = np.float32(r["marks"].split()).reshape(8,5,2)
                    rows.append(dict(r,label=int(r["label"]),marks=marks,x=x,i=i))
    return rows


def main(name, arm, minutes):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.manual_seed(319)
    rng = random.Random(319)
    train = [r for r in load() if r["split"]=="train"]
    pools = {(s,y):[r for r in train if r["source"]==s and r["label"]==y] for s in ("ffpp","celeb","dfdc") for y in (0,1)}
    model = efficientnet_b0(num_classes=2)
    model.load_state_dict(torch.load(A/"phase39-selected.pt",map_location="cpu",weights_only=True)["model"])
    model.features[:-4].requires_grad_(False)
    model.eval()
    model.classifier.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=5e-5)
    start, step, losses = time.time(), 0, []
    while time.time()-start<60*minutes:
        images, labels = [], []
        for source in ("ffpp","celeb","dfdc"):
            for y in (0,1):
                for r in rng.sample(pools[source,y],2):
                    frame = rng.randrange(8)
                    x, seed = np.asarray(r["x"][r["i"]][frame:frame+1]), rng.randrange(2**31)
                    images.append(degrade(x,seed))
                    labels.append(y)
                    if arm=="blend" and y==0:
                        edit = self_blend(x,r["marks"][frame:frame+1],seed+1)
                        if edit is not None:
                            # Same degradation as its genuine twin.
                            images.append(degrade(edit,seed))
                            labels.append(1)
        x = torch.from_numpy(np.concatenate(images)).permute(0,3,1,2)
        y = torch.tensor(labels)
        loss = torch.nn.functional.cross_entropy(model(model_input(x,"cpu")),y,reduction="none")
        # Equal total weight for genuine and edited frames.
        loss = (loss[y==0].mean()+loss[y==1].mean())/2
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        losses.append(loss.item())
        if step%25==0:
            print(name,step,round(time.time()-start),round(float(np.mean(losses[-25:])),4),flush=True)
    torch.save(dict(model=model.state_dict(),arm=arm,steps=step),OUT/f"{name}.pt")
    (OUT/f"{name}.json").write_text(json.dumps(dict(arm=arm,steps=step,loss=losses)))


if __name__=="__main__":
    main(sys.argv[1],sys.argv[2],float(sys.argv[3]))
