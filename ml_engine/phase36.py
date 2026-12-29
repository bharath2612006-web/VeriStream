"""Paired, video-only DFDC sample benchmark with frozen checkpoints."""
import csv
import hashlib
import json
import re
import sys
import tempfile
import threading
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models import efficientnet_b0

from face_crop import FaceCrop
from phase31 import MODEL, DETECTOR, eight, verify, metrics
from phase35 import SHA, TRAIN, T, load, report
from video_baseline import model_input

ARCHIVE = "ffe0ca18e0d1342612e56cb3d55addb069c9e0e32781ef104c7c698b23a387c4"


def labels_for(metadata, members):
    if len(members)!=401 or set(members)!=set(metadata)|{"metadata.json"}:
        raise ValueError("Unexpected archive members")
    if any(not re.fullmatch(r"[a-z]{10}[.]mp4",p) for p in metadata):
        raise ValueError("Unexpected filename")
    if Counter(v["label"] for v in metadata.values())!={"FAKE":323,"REAL":77}:
        raise ValueError("Unexpected label counts")
    return {p:int(v["label"]=="FAKE") for p,v in metadata.items()}


def summary(rows):
    result = report(rows)
    result["phase22"] = result.pop("previous")
    result["phase34"] = result.pop("current")
    result["reference_050"] = dict(phase34=result.pop("reference"),
        phase22=metrics([dict(label=r["label"],score=r["old"]) for r in rows],.5))
    result.update(videos=len(rows),threshold=T,archive_sha256=ARCHIVE,
                  phase22_sha256=MODEL,phase34_sha256=SHA,
                  face_coverage=sum(r["face_frames"] for r in rows)/(8*len(rows)),
                  no_faces=sum(r["face_frames"]==0 for r in rows))
    return result


@torch.inference_mode()
def run(archive,out):
    assets = Path("artifacts/ffpp")
    verify(archive,ARCHIVE)
    verify(assets/"phase33/phase33.csv",TRAIN)
    with (assets/"phase33/phase33.csv").open() as f:
        known = {r["sha256"] for r in csv.DictReader(f)}
    detector = assets/"yunet.onnx"
    verify(detector,DETECTOR)
    seed = assets/"phase22-selected.pt"
    verify(seed,MODEL)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    baseline = efficientnet_b0(weights=None,num_classes=2)
    baseline.load_state_dict(torch.load(seed,map_location="cpu",weights_only=True)["model"])
    models = [baseline.cuda().eval(), load(assets/"phase34")]
    print("Verified both checkpoints", torch.cuda.get_device_name(),flush=True)
    local = threading.local()

    def decode(path):
        if not hasattr(local,"crop"):
            local.crop = FaceCrop(detector)
        before = local.crop.hits
        frames = eight(path,local.crop)
        return frames,local.crop.hits-before

    def score(x,model):
        with torch.autocast("cuda",dtype=torch.float16):
            logits = model(x)
        logits = logits.float().reshape(-1,8,2).mean(1).cpu()
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite model output")
        return logits.softmax(1)[:,1].tolist()

    rows = []
    with zipfile.ZipFile(archive) as z, ThreadPoolExecutor(3) as pool:
        labels = labels_for(json.loads(z.read("metadata.json")),z.namelist())
        out.mkdir(parents=True,exist_ok=False)
        names = sorted(labels)
        with (out/"predictions.csv").open("x",newline="") as file:
            writer = csv.DictWriter(file,fieldnames=["path","label","old","score","phase22_prediction",
                                                      "phase34_prediction","face_frames","sha256"])
            writer.writeheader()
            for start in range(0,len(names),24):
                chunk = names[start:start+24]
                with tempfile.TemporaryDirectory() as tmp:
                    digests = {}
                    for name in chunk:
                        data = z.read(name)
                        digest = hashlib.sha256(data).hexdigest()
                        if digest in known:
                            raise ValueError("Duplicate or training overlap: "+name)
                        known.add(digest)
                        digests[name] = digest
                        (Path(tmp)/name).write_bytes(data)
                    samples = list(pool.map(decode,[Path(tmp)/n for n in chunk]))
                for j in range(0,len(chunk),4):
                    clips,hits = zip(*samples[j:j+4])
                    x = model_input(torch.from_numpy(np.concatenate(clips)).permute(0,3,1,2),"cuda")
                    old,new = [score(x,m) for m in models]
                    for n,a,b,h in zip(chunk[j:j+4],old,new,hits,strict=True):
                        row = dict(path=n,label=labels[n],old=a,score=b,phase22_prediction=int(a>=T),
                                   phase34_prediction=int(b>=T),face_frames=h,sha256=digests[n])
                        writer.writerow(row)
                        rows.append(row)
                file.flush()
                print(len(rows),"/",len(names),flush=True)
    result = summary(rows)
    result["device"] = torch.cuda.get_device_name()
    (out/"test.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
