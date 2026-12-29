"""Phase 3.15: trained BiGRU epoch 2 against saved Phase 3.9 scores, on CPU.

python phase315.py run KEY DATA CHECKPOINT OUT   (KEY is ffpp, celeb or dfdc)
python phase315.py merge OUT
"""
import csv
import hashlib
import json
import sys
import tempfile
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models import efficientnet_b0

from face_crop import FaceCrop
from phase31 import ARCHIVE as CELEB, DETECTOR, eight, metrics, verify
from phase310 import NEW, inputs
from phase35 import T
from phase36 import ARCHIVE as DFDC
from video_baseline import model_input

A = Path("artifacts/ffpp")
RESUME = "f270c2f1d3e3af6c41caefddbb4558c48959b3f77e8fae8d8b892e689c309082"
MANIFEST = "cac5898cf451a54bd450b8c785fa2eac3c9ad0661a23a8425629aeda7a073a84"
PRIOR = {"ffpp":"dbd54b1380d6aadbb700cdb41f77f17e3a82d053747fd2a02c5df6af91e57792", "celeb":"20e3aa935a6fd901767eeb71513d85789b15e6d7835b20e47961686a631280cc", "dfdc":"cfa5bbd02824785b34f508d2fd042e8440154a8ba67cd06819983b1f834bb751"}
COUNTS = {"ffpp":700, "celeb":518, "dfdc":400}
TOLERANCE = 1e-3


class Temporal(torch.nn.Module):
    """Same modules and forward pass as Phase314-Kaggle.ipynb."""
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.norm = torch.nn.LayerNorm(1280)
        self.gru = torch.nn.GRU(1280,128,batch_first=True,bidirectional=True)
        self.classifier = torch.nn.Sequential(torch.nn.Dropout(.3),torch.nn.Linear(256,2))

    def encode(self, x):
        return self.base.avgpool(self.base.features(x)).flatten(1)

    def forward(self, features):
        """Return the Phase 3.9 logits and the BiGRU-corrected logits."""
        baseline = self.base.classifier(features).mean(1)
        _, hidden = self.gru(self.norm(features))
        return baseline, baseline + self.classifier(torch.cat([hidden[0],hidden[1]],dim=1))


def load(path):
    verify(path,RESUME)
    s = torch.load(path,map_location="cpu",weights_only=True)
    if s["run"]!=("phase314-v1",NEW,MANIFEST,6,2,T) or s["epoch"]!=2:
        raise ValueError("Wrong checkpoint")
    model = Temporal(efficientnet_b0(weights=None,num_classes=2))
    model.load_state_dict(s["model"])
    return model.eval()


def compare(rows, threshold=T):
    """Paired results. The exact McNemar p-value treats clips as independent."""
    result = {k:metrics([dict(label=r["label"],score=r[k]) for r in rows],threshold) for k in ("phase39","bigru")}
    for y,up,down in [(1,"recovered","new_misses"),(0,"new_alarms","cleared_alarms")]:
        group = [r for r in rows if r["label"]==y]
        result[up] = sum(r["phase39"]<threshold<=r["bigru"] for r in group)
        result[down] = sum(r["bigru"]<threshold<=r["phase39"] for r in group)
    better = result["recovered"]+result["cleared_alarms"]
    worse = result["new_misses"]+result["new_alarms"]
    n = better+worse
    tail = sum(comb(n,k) for k in range(min(better,worse)+1))
    result.update(fixed=better,broken=worse,mcnemar_p=min(1.0,2*tail/2**n))
    return result


@torch.inference_mode()
def run(key,data,checkpoint,out):
    saved = A/"phase310-results"/(key+".csv")
    verify(saved,PRIOR[key])
    verify(A/"phase313/phase313.csv",MANIFEST)
    verify(A/"yunet.onnx",DETECTOR)
    archive = {"dfdc":data/"DFDC/train_sample_videos.zip","ffpp":A/"phase23-test.zip",
               "celeb":data/"Celeb-DF-v2.zip"}[key]
    if key!="ffpp":
        verify(archive,DFDC if key=="dfdc" else CELEB)
    with (A/"phase313/phase313.csv").open() as f:
        train = list(csv.DictReader(f))
    seen = {r["sha256"] for r in train}
    protected = {v for r in train if r["source"]=="dfdc" for v in (r["family"],Path(r["path"]).name)}
    with saved.open() as f:
        baseline = list(csv.DictReader(f))
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = load(checkpoint)
    model.base.to(memory_format=torch.channels_last)
    out.mkdir(parents=True,exist_ok=True)
    local = threading.local()

    def decode(item):
        r,blob,sha = item
        if not hasattr(local,"crop"):
            local.crop = FaceCrop(A/"yunet.onnx")
        before = local.crop.hits
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp)/"video.mp4"
            video.write_bytes(blob)
            frames = eight(video,local.crop)
        return r,sha,frames,local.crop.hits-before

    rows, features = [], []
    print("Starting",key,flush=True)
    with ThreadPoolExecutor(2) as pool, zipfile.ZipFile(archive) as z, \
            (out/(key+".csv")).open("x",newline="") as file:
        source = inputs(key,z,baseline,protected)
        pending = [pool.submit(decode,item) for _,item in zip(range(4),source)]
        while pending:
            r,sha,frames,hits = pending.pop(0).result()
            item = next(source,None)
            if item:
                pending.append(pool.submit(decode,item))
            if sha in seen or sha!=r["sha256"]:
                raise ValueError("Overlap or changed video: "+r["path"])
            seen.add(sha)
            x = model_input(torch.from_numpy(frames).permute(0,3,1,2),"cpu")
            feature = model.encode(x)
            old,new = (v[0] for v in model(feature[None]))
            if not torch.isfinite(new).all():
                raise ValueError("Invalid logits")
            replay = old.softmax(0)[1].item()
            if abs(replay-float(r["phase39"]))>TOLERANCE:
                raise ValueError(f"Phase 3.9 score not reproduced: {r['path']}")
            row = dict(path=r["path"],label=int(r["label"]),phase39=float(r["phase39"]),replay=replay,
                       bigru=new.softmax(0)[1].item(),margin=(new[1]-new[0]).item(),
                       face_frames=hits,sha256=sha)
            if not rows:
                writer = csv.DictWriter(file,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            features.append(feature.numpy())
            if len(rows)%50==0:
                file.flush()
                print(key,len(rows),flush=True)
    np.save(out/(key+"-features.npy"),np.stack(features))
    result = compare(rows)
    result["max_replay_error"] = max(abs(r["replay"]-r["phase39"]) for r in rows)
    if key=="ffpp":
        result["by_method"] = {m:compare([r for r in rows if not r["label"] or r["path"].startswith(m+"/")])
                               for m in sorted({r["path"].split("/")[0] for r in rows if r["label"]})}
    (out/(key+".json")).write_text(json.dumps(result,indent=2,allow_nan=False))
    print("Done",key,flush=True)


def merge(out):
    """Pool completed datasets. The JSON file marks a finished run."""
    report = dict(threshold=T,checkpoint_sha256=RESUME,phase39_sha256=NEW,epoch=2,device="cpu",
                  datasets={},reference_050={})
    pooled = []
    for key,count in COUNTS.items():
        report["datasets"][key] = json.loads((out/(key+".json")).read_text())
        with (out/(key+".csv")).open() as f:
            rows = [dict(label=int(r["label"]),phase39=float(r["phase39"]),bigru=float(r["bigru"]))
                    for r in csv.DictReader(f)]
        if len(rows)!=count:
            raise ValueError("Incomplete "+key)
        report["reference_050"][key] = compare(rows,.5)
        pooled += rows
    report["pooled"] = compare(pooled)
    report["reference_050"]["pooled"] = compare(pooled,.5)
    (out/"test.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    return report


if __name__=="__main__":
    if sys.argv[1]=="merge":
        print(json.dumps(merge(Path(sys.argv[2]))["pooled"],indent=2))
    else:
        run(sys.argv[2],*map(Path,sys.argv[3:]))
