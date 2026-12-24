"""Frozen Phase 3.4 benchmark and paired comparison with Phase 2.2."""
import csv
import hashlib
import json
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models import efficientnet_b0
from phase31 import ARCHIVE, MODEL, DETECTOR, verify, parse_list, eight, metrics
from face_crop import FaceCrop
from video_baseline import model_input

SHA = "c2a799ce989dfa5661473c78af3b8eb88d32c60b4d1d324113164f34c1d0b5aa"
FF = "d20dc137c46548e5d4ab2499f40f5fc96d77090331f3fedac7086b5cf136d970"
TRAIN = "74f4235033694717d05f90022e7412decf2d6d4f43b12e15e930088d7b90d067"
T = 0.48


def load(root):
    path = root/"phase34-selected.pt"
    verify(path,SHA)
    s = torch.load(path,map_location="cpu",weights_only=True)
    r = torch.load(root/"phase34-resume.pt",map_location="cpu",weights_only=True)
    report = json.loads((root/"metrics.json").read_text(encoding="utf-8-sig"))
    if (s["epoch"],s["source"],s["threshold"],s["frames"],s["image_size"],s["face_crop"])!=(1,MODEL,T,8,320,True):
        raise ValueError("Unexpected weights")
    if (report["manifest_sha256"],report["source"],report["selected_epoch"],report["threshold"])!=(TRAIN,MODEL,1,T):
        raise ValueError("Wrong report")
    if report["validation"]!=r["history"] or min(range(len(r["history"])),key=lambda i:r["history"][i]["loss"])!=1:
        raise ValueError("Unexpected validation history")
    if s["model"].keys()!=r["best"].keys() or any(not torch.equal(v,r["best"][k]) for k,v in s["model"].items()):
        raise ValueError("Selected tensors differ from resume file")
    model = efficientnet_b0(weights=None,num_classes=2)
    model.load_state_dict(s["model"])
    return model.cuda().eval()


def previous(path, labels):
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if len(rows)!=len(labels) or {r["path"]:int(r["label"]) for r in rows}!=labels:
        raise ValueError("Different test set")
    if any(int(r["prediction"])!=int(float(r["score"])>=T) for r in rows):
        raise ValueError("Baseline cutoff mismatch")
    return {r["path"]:float(r["score"]) for r in rows}


def report(rows):
    result = dict(previous=metrics([dict(label=r["label"],score=r["old"]) for r in rows],T),
                  current=metrics(rows,T),reference=metrics(rows,.5))
    for label,up,down in [(1,"recovered","new_misses"),(0,"new_false_alarms","cleared_false_alarms")]:
        group = [r for r in rows if r["label"]==label]
        result[up] = sum(r["old"]<T<=r["score"] for r in group)
        result[down] = sum(r["score"]<T<=r["old"] for r in group)
    return result


@torch.inference_mode()
def evaluate(model,detector,root,labels,hashes,old,out):
    local = threading.local()
    def sample(p):
        if not hasattr(local,"crop"):
            local.crop = FaceCrop(detector)
        verify(root/p,hashes[p])
        before = local.crop.hits
        clip = eight(root/p,local.crop)
        return clip,local.crop.hits-before
    rows = []
    names = list(labels)
    with ThreadPoolExecutor(3) as pool, out.open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=["path","label","old","score","prediction","face_frames"])
        writer.writeheader()
        for start in range(0,len(names),24):
            chunk = names[start:start+24]
            samples = pool.map(sample,chunk)
            for j in range(0,len(chunk),4):
                batch = chunk[j:j+4]
                clips,hits = zip(*(next(samples) for p in batch))
                x = torch.from_numpy(np.concatenate(clips)).permute(0,3,1,2)
                with torch.autocast("cuda",dtype=torch.float16):
                    logits = model(model_input(x,"cuda"))
                logits = logits.float().reshape(len(batch),8,2).mean(1).cpu()
                if not torch.isfinite(logits).all():
                    raise ValueError("Invalid logits")
                for p,s,h in zip(batch,logits.softmax(1)[:,1].tolist(),hits,strict=True):
                    row = dict(path=p,label=labels[p],old=old[p],score=s,prediction=int(s>=T),face_frames=h)
                    writer.writerow(row)
                    rows.append(row)
            f.flush()
            if len(rows)%96==0 or len(rows)==len(names):
                print(out.name,len(rows),len(names),flush=True)
    result = report(rows)
    result["face_coverage"] = sum(r["face_frames"] for r in rows)/(8*len(rows))
    result["by_method"] = {m:report([r for r in rows if not r["label"] or r["path"].startswith(m+"/")])
                           for m in sorted({r["path"].split("/")[0] for r in rows if r["label"]})}
    print(result["current"],flush=True)
    return result


def run(ff,archive,out):
    assets = Path("artifacts/ffpp")
    detector = assets/"yunet.onnx"
    verify(detector,DETECTOR)
    verify(assets/"phase33/phase33.csv",TRAIN)
    with (assets/"phase33/phase33.csv").open() as f:
        used = {r["sha256"] for r in csv.DictReader(f)}
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model = load(assets/"phase34")
    print("Verified epoch 1",torch.cuda.get_device_name(),flush=True)
    with zipfile.ZipFile(assets/"phase23-test.zip") as z:
        manifest = z.read("phase23.json")
    if hashlib.sha256(manifest).hexdigest()!=FF:
        raise ValueError("Incorrect FF++ manifest")
    hashes = json.loads(manifest)
    labels = {p:int(not p.startswith("real/")) for p in sorted(hashes)}
    old = previous(assets/"phase34/phase23.csv",labels)
    if used.intersection(hashes.values()):
        raise ValueError("FF++ overlap")
    out.mkdir(parents=True,exist_ok=False)
    summary = dict(checkpoint=SHA,threshold=T,device=torch.cuda.get_device_name())
    summary["ffpp"] = evaluate(model,detector,ff,labels,hashes,old,out/"ffpp.csv")
    (out/"ffpp.json").write_text(json.dumps(summary,indent=2))
    verify(archive,ARCHIVE)
    with zipfile.ZipFile(archive) as z:
        labels = parse_list(z.read("List_of_testing_videos.txt").decode())
        hashes = {p:hashlib.sha256(z.read(p)).hexdigest() for p in labels}
    if used.intersection(hashes.values()):
        raise ValueError("Celeb-DF overlap")
    old = previous(assets/"phase31/predictions.csv",labels)
    summary["celeb"] = evaluate(model,detector,archive.with_suffix(""),labels,hashes,old,out/"celeb.csv")
    (out/"test.json").write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
