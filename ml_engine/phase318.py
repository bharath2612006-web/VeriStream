"""Phase 3.18: one frozen Phase 3.9 test on Google's DeepFakeDetection videos.

python phase318.py fetch DATA             download the fixed sample (resumable)
python phase318.py run DATA OUT SHARD     score shard 0, 1 or 2
python phase318.py merge OUT              pool the three shards
"""
import csv
import hashlib
import json
import os
import random
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

A = Path("artifacts/ffpp")
BASE = "https://kaldir.vc.in.tum.de/faceforensics/v3/"
LIST_SHA = "46ab53a485fadd440cc48410bf3e5937a3d085985f6c529b3582d7415aae6653"
MANIFEST = "cac5898cf451a54bd450b8c785fa2eac3c9ad0661a23a8425629aeda7a073a84"
T, SHARDS, REAL, FAKE = 0.48, 3, 363, 358
# Six frames long, so eight frames cannot be sampled. Every other clip has at least eight.
TOO_SHORT = {"manipulated_sequences/DeepFakeDetection/c23/videos/12_06__secret_conversation__F3I4PDYF.mp4"}
# Two-person originals listed once per actor as byte-identical files. One copy counts.
REPEATS = 7


def select(listing):
    """All originals and one seeded random edit of each original that has any."""
    edits = defaultdict(list)
    for name in listing["DeepFakesDetection"]:
        actors, scene, _ = name.split("__")
        edits[actors.split("_")[0]+"__"+scene].append(name)
    rng = random.Random(318)
    rows = []
    for name in sorted(listing["actors"]):
        actor, scene = name.split("__")
        rows.append(dict(path=f"original_sequences/actors/c23/videos/{name}.mp4",label=0,actor=actor,scene=scene))
        if edits[name]:
            edit = rng.choice(sorted(edits[name]))
            rows.append(dict(path=f"manipulated_sequences/DeepFakeDetection/c23/videos/{edit}.mp4",
                             label=1,actor=actor,scene=scene))
    return rows


def download(url, path, tries=4):
    """Write to a temporary name, so an existing file is always complete."""
    if path.is_file():
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    part = path.with_suffix(".part")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url,timeout=60) as r, part.open("wb") as f:
                size = int(r.headers["Content-Length"])
                while block := r.read(1<<20):
                    f.write(block)
            if part.stat().st_size!=size:
                raise OSError("Incomplete download")
            os.replace(part,path)
            return
        except OSError:
            if attempt==tries-1:
                raise
            time.sleep(2**attempt)


def load_listing(data):
    raw = (data/"filenames.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=LIST_SHA:
        raise ValueError("Unexpected file list")
    rows = select(json.loads(raw))
    if [sum(r["label"]==y for r in rows) for y in (0,1)]!=[REAL,FAKE]:
        raise ValueError("Unexpected sample")
    return rows


def fetch(data):
    download(BASE+"misc/deepfake_detection_filenames.json",data/"filenames.json")
    rows = load_listing(data)
    with ThreadPoolExecutor(3) as pool:
        for i,_ in enumerate(pool.map(lambda r:download(BASE+r["path"],data/r["path"]),rows),1):
            if i%20==0 or i==len(rows):
                print(f"Downloaded {i} / {len(rows)}",flush=True)
    print("Dataset ready",flush=True)


def interval(rows, value, draws=1000):
    """95% bootstrap interval resampling the actors, who appear in many clips."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["actor"]].append(r)
    rng, names, results = random.Random(318), sorted(groups), []
    for _ in range(draws):
        sample = [r for n in rng.choices(names,k=len(names)) for r in groups[n]]
        if len({r["label"] for r in sample})==2:
            results.append(value(sample))
    results.sort()
    return [results[int(len(results)*q)] for q in (.025,.975)]


def summary(rows):
    from phase31 import metrics
    result = metrics(rows,T)
    result["balanced_accuracy_95"] = interval(rows,lambda s:sum(
        sum((r["score"]>=T)==bool(y) for r in s if r["label"]==y)/sum(r["label"]==y for r in s) for y in (0,1))/2)
    result["reference_050"] = metrics(rows,.5)
    result["coverage"] = sum(r["face_frames"] for r in rows)/(8*len(rows))
    result["by_scene"] = {}
    for scene in sorted({r["scene"] for r in rows}):
        part = [r for r in rows if r["scene"]==scene]
        result["by_scene"][scene] = {k:[sum((r["score"]>=T) for r in part if r["label"]==y),
                                        sum(r["label"]==y for r in part)]
                                     for y,k in ((0,"flagged_real"),(1,"caught_edits"))}
    return result


def run(data,out,shard):
    import cv2
    import torch
    from torchvision.models import efficientnet_b0
    from face_crop import FaceCrop
    from phase31 import DETECTOR, eight, verify
    from phase310 import NEW
    from video_baseline import model_input
    rows = load_listing(data)
    if shard not in range(SHARDS):
        raise ValueError("Shard must be 0, 1 or 2")
    missing = [r["path"] for r in rows if not (data/r["path"]).is_file()]
    if missing:
        raise ValueError(f"{len(missing)} videos missing. Run fetch again.")
    checkpoint = A/"phase39-selected.pt"
    verify(checkpoint,NEW)
    verify(A/"yunet.onnx",DETECTOR)
    verify(A/"phase313/phase313.csv",MANIFEST)
    with (A/"phase313/phase313.csv").open() as f:
        train = {r["sha256"] for r in csv.DictReader(f)}
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = efficientnet_b0(weights=None,num_classes=2)
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True)["model"])
    model.eval().to(memory_format=torch.channels_last)
    crop = FaceCrop(A/"yunet.onnx")
    out.mkdir(parents=True,exist_ok=True)
    part = out/f"shard{shard}.partial"
    done = set()
    if part.is_file():
        with part.open(newline="") as file:
            done = {r["path"] for r in csv.DictReader(file)}
    with torch.inference_mode(), part.open("a" if done else "w",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=["path","label","actor","scene","score","face_frames","sha256"])
        if not done:
            writer.writeheader()
        for i,r in enumerate(rows[shard::SHARDS],1):
            if r["path"] in done|TOO_SHORT:
                continue
            path = data/r["path"]
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if sha in train:
                raise ValueError("Training overlap: "+r["path"])
            before = crop.hits
            x = torch.from_numpy(eight(path,crop)).permute(0,3,1,2)
            logits = model(model_input(x,"cpu")).mean(0)
            if not torch.isfinite(logits).all():
                raise ValueError("Invalid logits: "+r["path"])
            writer.writerow(dict(r,score=logits.softmax(0)[1].item(),face_frames=crop.hits-before,sha256=sha))
            if i%40==0:
                file.flush()
                print("shard",shard,i,flush=True)
    os.replace(part,out/f"shard{shard}.csv")


def merge(out):
    rows = []
    for shard in range(SHARDS):
        with (out/f"shard{shard}.csv").open() as f:
            rows += [dict(r,label=int(r["label"]),score=float(r["score"]),face_frames=int(r["face_frames"]))
                     for r in csv.DictReader(f)]
    expected = REAL+FAKE-len(TOO_SHORT)
    if len(rows)!=expected or len({r["path"] for r in rows})!=expected:
        raise ValueError("Incomplete or duplicated results")
    unique = {}
    for r in sorted(rows,key=lambda r:r["path"]):
        if unique.setdefault(r["sha256"],r)["label"]!=r["label"]:
            raise ValueError("Conflicting labels")
    rows = list(unique.values())
    if len(rows)!=expected-REPEATS:
        raise ValueError("Unexpected duplicate files")
    result = dict(model="phase39-epoch3",threshold=T,dataset="DeepFakeDetection c23 sample",excluded=sorted(TOO_SHORT),repeats_removed=REPEATS,**summary(rows))
    (out/"test.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


if __name__=="__main__":
    command, *paths = sys.argv[1:]
    if command=="fetch":
        fetch(Path(paths[0]))
    elif command=="run":
        run(Path(paths[0]),Path(paths[1]),int(paths[2]))
    elif command=="merge":
        print(json.dumps(merge(Path(paths[0])),indent=2))
