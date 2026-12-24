"""Frozen CPU benchmark against saved Phase 2.2 and Phase 3.4 predictions."""
import csv
import hashlib
import tempfile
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

from face_crop import FaceCrop
from phase31 import DETECTOR, MODEL, eight, metrics, parse_list, verify
from phase35 import SHA, T, FF
from phase36 import labels_for, ARCHIVE
from video_baseline import model_input

A = Path("artifacts/ffpp")
NEW = "268fcb593fbcd6112d334566425df8fd03204d30f1d70cb051da24b84b4ad91b"
TRAIN = "4a7d7ea87335cb58596ea5cc110c0b2c475ca7c585c984703cc98be98fc05b67"
PRIOR = {
    "dfdc": ("phase36/predictions.csv","a36a231094b5f931611621c750ca0b0fa1532a15b507c7c3349a87c0536a4a50"),
    "ffpp": ("phase35/ffpp.csv","cde0cc31120e8db7c9c00502cd58db2c97e8009d12aed1d80afec76886de5dde"),
    "celeb": ("phase35/celeb.csv","91bce10ba1a05674d9c0c026283690db034d6daa4bbc377f00a88c40314e51a8")}
KEYS = ("phase22","phase34","phase39")


def compare(rows):
    result = {k:metrics([dict(label=r["label"],score=r[k]) for r in rows],T) for k in KEYS}
    for y,up,down in [(1,"recovered","new_misses"),(0,"new_alarms","cleared_alarms")]:
        group = [r for r in rows if r["label"]==y]
        result[up] = sum(r["phase34"]<T<=r["phase39"] for r in group)
        result[down] = sum(r["phase39"]<T<=r["phase34"] for r in group)
    return result


def inputs(key,z,baseline,protected):
    if key=="dfdc":
        meta = json.loads(z.read("metadata.json"))
        labels = labels_for(meta,z.namelist())
        if protected.intersection(set(meta)|{m.get("original") for m in meta.values()}):
            raise ValueError("DFDC family overlap")
    elif key=="celeb":
        labels = parse_list(z.read("List_of_testing_videos.txt").decode())
    else:
        raw = z.read("phase23.json")
        if hashlib.sha256(raw).hexdigest()!=FF:
            raise ValueError("Unexpected manifest")
        hashes = json.loads(raw)
        labels = {p:int(not p.startswith("real/")) for p in hashes}
    if len(baseline)!=len(labels) or {r["path"]:int(r["label"]) for r in baseline}!=labels:
        raise ValueError("Baseline mismatch")
    for r in baseline:
        name = r["path"]
        data = z.read(name)
        sha = hashlib.sha256(data).hexdigest()
        if key=="ffpp" and sha!=hashes[name] or key=="dfdc" and sha!=r["sha256"]:
            raise ValueError(name)
        yield r, data, sha


@torch.inference_mode()
def run(data,checkpoint,out):
    verify(checkpoint,NEW)
    verify(A/"phase38/phase38.csv",TRAIN)
    verify(A/"yunet.onnx",DETECTOR)
    with (A/"phase38/phase38.csv").open() as f:
        train = list(csv.DictReader(f))
    seen = {r["sha256"] for r in train}
    protected = {v for r in train if r["source"]=="dfdc" for v in (r["family"],Path(r["path"]).name)}
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    s = torch.load(checkpoint,map_location="cpu",weights_only=True)
    if (s["epoch"],s["threshold"],s["frames"],s["image_size"],s["face_crop"],s["source"])!=(3,T,8,320,True,SHA):
        raise ValueError("Wrong model")
    model = efficientnet_b0(weights=None,num_classes=2)
    model.load_state_dict(s["model"])
    model.eval().to(memory_format=torch.channels_last)
    out.mkdir(exist_ok=False)
    local = threading.local()

    def decode(item):
        r,blob,sha = item
        if not hasattr(local,"crop"):
            local.crop = FaceCrop(A/"yunet.onnx")
        crop = local.crop
        before = crop.hits
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp)/"video.mp4"
            video.write_bytes(blob)
            frames = eight(video,crop)
        return r,sha,frames,crop.hits-before

    summary = dict(threshold=T,phase22_sha256=MODEL,phase34_sha256=SHA,phase39_sha256=NEW,
                   training_manifest=TRAIN,device="cpu",baselines="saved scores",datasets={})
    paths = {"dfdc":data/"DFDC/train_sample_videos.zip","ffpp":A/"phase23-test.zip",
             "celeb":data/"Celeb-DF-v2.zip"}
    with ThreadPoolExecutor(3) as pool:
        for key,(filename,digest) in PRIOR.items():
            verify(A/filename,digest)
            with (A/filename).open() as file:
                baseline = list(csv.DictReader(file))
            if key=="dfdc":
                verify(paths[key],ARCHIVE)
            if key=="celeb":
                from phase31 import ARCHIVE as CELEB
                verify(paths[key],CELEB)
            rows = []
            print("Starting",key,flush=True)
            with zipfile.ZipFile(paths[key]) as z, (out/(key+".csv")).open("x",newline="") as file:
                source = inputs(key,z,baseline,protected)
                pending = [pool.submit(decode,item) for _,item in zip(range(8),source)]
                while pending:
                    r,sha,frames,hits = pending.pop(0).result()
                    item = next(source,None)
                    if item:
                        pending.append(pool.submit(decode,item))
                    if sha in seen:
                        raise ValueError("Duplicate or training overlap: "+r["path"])
                    seen.add(sha)
                    x = torch.from_numpy(frames).permute(0,3,1,2)
                    logits = model(model_input(x,"cpu")).mean(0)
                    if not torch.isfinite(logits).all():
                        raise ValueError("Invalid logits")
                    row = dict(path=r["path"],label=int(r["label"]),phase22=float(r["old"]),
                               phase34=float(r["score"]),phase39=logits.softmax(0)[1].item(),
                               face_frames=hits,previous_faces=int(r["face_frames"]),sha256=sha)
                    row["prediction"] = int(row["phase39"]>=T)
                    if not rows:
                        writer = csv.DictWriter(file,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    rows.append(row)
                    if len(rows)%50==0:
                        file.flush()
                        print(key,len(rows),flush=True)
            result = compare(rows)
            result["face_changes"] = sum(r["face_frames"]!=r["previous_faces"] for r in rows)
            result["coverage"] = sum(r["face_frames"] for r in rows)/(8*len(rows))
            if key=="ffpp":
                result["by_method"] = {name:compare([r for r in rows if not r["label"] or r["path"].startswith(name+"/")])
                                       for name in sorted({r["path"].split("/")[0] for r in rows if r["label"]})}
            summary["datasets"][key] = result
            print(key,result["phase39"],flush=True)
            (out/(key+".json")).write_text(json.dumps(result,indent=2,allow_nan=False))
    (out/"test.json").write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
