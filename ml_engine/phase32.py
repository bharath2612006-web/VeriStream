"""Frozen-model diagnostics. Alternative inputs only run outside the official list."""
import argparse
import csv
import io
import json
import re
import threading
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np
import torch
from face_crop import FaceCrop
from phase31 import ARCHIVE, MODEL, DETECTOR, verify, parse_list, metrics
from torchvision.models import efficientnet_b0
from video_baseline import model_input

local = threading.local()


def inputs(path, detector, experiment=False):
    if not hasattr(local, "crop"):
        local.crop = FaceCrop(detector)
    clips = {"base": []}
    if experiment:
        clips.update(dense=[], wide=[])
    sizes, sharpness, brightness = [], [], []
    with av.open(path) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 2
        n = stream.frames
        base = {i*(n-1)//7 for i in range(8)}
        dense = {i*(n-1)//15 for i in range(16)} if experiment else set()
        for i, frame in enumerate(video.decode(stream)):
            if i not in base | dense:
                continue
            box = local.crop.bounds(frame)
            if box:
                x,y,r,b = box
                rgb = frame.to_ndarray(format="rgb24")
                face = av.VideoFrame.from_ndarray(rgb[y:b,x:r], format="rgb24")
            else:
                face = frame
            def resize(f):
                return f.reformat(width=320,height=320,format="rgb24").to_ndarray()
            image = resize(face)
            if i in dense:
                clips["dense"].append(image)
            if i in base:
                clips["base"].append(image)
                if box:
                    sizes.append(r-x)
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                brightness.append(gray.mean())
                sharpness.append(cv2.Laplacian(gray, cv2.CV_32F).var())
                if experiment:
                    wide = frame
                    if box:
                        side = min(frame.width,frame.height,round((r-x)*1.4))
                        left = min(frame.width-side,max(0,(x+r-side)//2))
                        top = min(frame.height-side,max(0,(y+b-side)//2))
                        wide = av.VideoFrame.from_ndarray(rgb[top:top+side,left:left+side],format="rgb24")
                    clips["wide"].append(resize(wide))
    if any(len(v) != (16 if k=="dense" else 8) for k,v in clips.items()):
        raise ValueError("Incomplete sampling")
    return clips, dict(hits=len(sizes),crop_px=float(np.median(sizes)) if sizes else 0,
                       sharpness=float(np.median(sharpness)),brightness=float(np.mean(brightness)))


def development(names, official):
    def ids(path):
        return set(re.findall(r"id\d+",path))
    used = set().union(*(ids(p) for p in official))
    return sorted(p for p in names if p.endswith(".mp4") and p not in official and ids(p)
                  and not ids(p) & used and p.split("/")[0] in ("Celeb-real","Celeb-synthesis"))


def aggregate(logits):
    return logits.mean(0).softmax(0)[1].item()


@torch.inference_mode()
def run(archive, assets, out):
    verify(archive,ARCHIVE)
    weights, detector = assets/"phase22-selected.pt", assets/"yunet.onnx"
    verify(weights,MODEL)
    verify(detector,DETECTOR)
    with zipfile.ZipFile(archive) as z:
        official = parse_list(z.read("List_of_testing_videos.txt").decode())
        dev = development(z.namelist(),official)
        if len(dev)!=75:
            raise ValueError("Unexpected development set")
        extra = {p:z.read(p) for p in dev}
    with (assets/"phase31/predictions.csv").open() as f:
        previous = {r["path"]:r for r in csv.DictReader(f)}
    if set(previous)!=set(official):
        raise ValueError("Incomplete Phase 3.1 inputs")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    model = efficientnet_b0(weights=None,num_classes=2)
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["model"])
    model.cuda().eval()
    out.mkdir(parents=True,exist_ok=False)
    def load(p):
        if p in extra:
            return inputs(io.BytesIO(extra[p]),detector,True)
        return inputs(str(archive.with_suffix("")/p),detector)
    with ThreadPoolExecutor(2) as pool:
        for split, names in [("dev",dev),("audit",list(official))]:
            with (out/(split+".csv")).open("x",newline="") as file:
                for start in range(0,len(names),4):
                    batch = names[start:start+4]
                    data = list(pool.map(load,batch))
                    results = {}
                    for key in data[0][0]:
                        x = torch.from_numpy(np.concatenate([d[0][key] for d in data])).permute(0,3,1,2)
                        with torch.autocast("cuda",dtype=torch.float16):
                            logits = torch.cat([model(model_input(t,"cuda")) for t in x.split(32)])
                        if not torch.isfinite(logits).all():
                            raise ValueError("Invalid logits")
                        results[key] = logits.float().cpu().reshape(len(batch),-1,2)
                    for j,p in enumerate(batch):
                        row = dict(path=p,label=int(p.startswith("Celeb-synthesis/")),**data[j][1])
                        row.update({k:aggregate(v[j]) for k,v in results.items()})
                        scores = results["base"][j].softmax(1)[:,1].tolist()
                        row.update({f"s{i}":v for i,v in enumerate(scores)})
                        if split=="audit":
                            row["original"] = float(previous[p]["score"])
                            if row["label"]!=official[p] or (row["original"]>=.48)!=(row["base"]>=.48):
                                raise ValueError("Prediction mismatch "+p)
                        if start==j==0:
                            writer = csv.DictWriter(file,fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                    file.flush()
                    if start%40==0 or start+4>=len(names):
                        print(split,min(start+4,len(names)),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.archive,Path("artifacts/ffpp"),args.out)
