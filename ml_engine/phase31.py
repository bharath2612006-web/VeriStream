"""Evaluate the frozen Phase 2.2 model on the Celeb-DF v2 official test list."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import zipfile

import av
import cv2
import numpy as np
import torch
from torchvision.models import efficientnet_b0
from face_crop import FaceCrop
from video_baseline import model_input

ARCHIVE = "b22f9d74d4b67bba698677fa2a05f84b26d8250258424a97c940ba94cb126fa2"
MODEL = "e69a71a904beabbed86dbc4775f4c8c08b2ec6aec9546a0e3574c4a18018da15"
DETECTOR = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
COUNTS = {"YouTube-real": 70, "Celeb-real": 108, "Celeb-synthesis": 340}


def parse_list(text):
    labels = {}
    for line in text.splitlines():
        tag, name = line.split()
        group = name.split("/")[0]
        if group not in COUNTS or not re.fullmatch(r"[A-Za-z-]+/[A-Za-z0-9_-]+\.mp4", name):
            raise ValueError(name)
        fake = int(group == "Celeb-synthesis")
        if tag != str(1-fake) or name in labels:
            raise ValueError("Duplicate or mismatched label: " + name)
        labels[name] = fake
    if Counter(n.split("/")[0] for n in labels) != COUNTS:
        raise ValueError("Unexpected official test counts")
    return labels


def verify(file, expected):
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {file}")


def prepare(archive, data):
    verify(archive, ARCHIVE)
    with zipfile.ZipFile(archive) as z:
        listing = "List_of_testing_videos.txt"
        labels = parse_list(z.read(listing).decode())
        for name in [listing, *labels]:
            path = data/name
            path.parent.mkdir(parents=True, exist_ok=True)
            content = z.read(name)
            if path.exists():
                if path.read_bytes() != content:
                    raise ValueError(f"Existing file differs: {path}")
            else:
                with path.open("xb") as dest:
                    dest.write(content)
    return labels


def metrics(rows, threshold):
    pos = [r["score"] for r in rows if r["label"]]
    neg = [r["score"] for r in rows if not r["label"]]
    tp = sum(s>=threshold for s in pos)
    fp = sum(s>=threshold for s in neg)
    tn,fn = len(neg)-fp,len(pos)-tp
    auc = sum((p>n)+0.5*(p==n) for p in pos for n in neg)/(len(pos)*len(neg))
    recall, specificity = tp/len(pos), tn/len(neg)
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,accuracy=(tp+tn)/len(rows),
                recall=recall,specificity=specificity,balanced_accuracy=(recall+specificity)/2,
                precision=tp/(tp+fp) if tp+fp else None, f1=2*tp/(2*tp+fp+fn),roc_auc=auc)


def eight(path, crop):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        count = stream.frames
        if count < 8:
            raise ValueError(str(path))
        indices = {k*(count-1)//7 for k in range(8)}
        frames = [crop(f).reformat(width=320, height=320, format="rgb24").to_ndarray()
                  for i,f in enumerate(container.decode(stream)) if i in indices]
        if len(frames) != 8:
            raise ValueError(str(path))
        return np.stack(frames)


@torch.inference_mode()
def evaluate(data, labels, assets, out):
    weights, detector = assets/"phase22-selected.pt", assets/"yunet.onnx"
    verify(weights, MODEL)
    verify(detector, DETECTOR)
    state = torch.load(weights, weights_only=True, map_location="cpu")
    if (state["threshold"],state["frames"],state["epoch"],state["image_size"],state["face_crop"]) != (0.48,8,3,320,True):
        raise ValueError("Wrong checkpoint metadata")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cv2.setNumThreads(1)
    crop = FaceCrop(detector)
    model = efficientnet_b0(weights=None, num_classes=2)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    out.mkdir(parents=True,exist_ok=False)
    print("Verified inputs",device,len(labels),flush=True)
    rows = []
    names = list(labels)
    with (out/"predictions.csv").open("x",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=["path","label","score","prediction","face_frames"])
        writer.writeheader()
        for start in range(0,len(names),4):
            batch = names[start:start+4]
            clips, hits = [], []
            for name in batch:
                before = crop.hits
                clips.append(eight(data/name,crop))
                hits.append(crop.hits-before)
            x = torch.from_numpy(np.concatenate(clips)).permute(0,3,1,2)
            with torch.autocast("cuda",dtype=torch.float16,enabled=device=="cuda"):
                logits = model(model_input(x,device))
            logits = logits.float().reshape(len(batch),8,2).mean(1).cpu()
            if not torch.isfinite(logits).all():
                raise ValueError("Invalid logits")
            for n,s,h in zip(batch,logits.softmax(1)[:,1].tolist(),hits,strict=True):
                row = dict(path=n,label=labels[n],score=s,prediction=int(s>=0.48),face_frames=h)
                writer.writerow(row)
                rows.append(row)
            file.flush()
            if len(rows)%40 == 0:
                print(len(rows),"/",len(labels),flush=True)
    result = dict(dataset="Celeb-DF v2 official test",archive_sha256=ARCHIVE,checkpoint_sha256=MODEL,
                  threshold=0.48,device=device,videos=len(rows),face_coverage=crop.hits/(8*len(rows)),
                  primary=metrics(rows,0.48),reference_050=metrics(rows,0.5),
                  flagged_by_source={g:sum(r["prediction"] for r in rows if r["path"].startswith(g+"/")) for g in COUNTS},
                  counts=COUNTS)
    (out/"test.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--assets",type=Path,default=Path("artifacts/ffpp"))
    args = parser.parse_args()
    data = args.archive.with_suffix("")
    evaluate(data,prepare(args.archive,data),args.assets,args.out)
