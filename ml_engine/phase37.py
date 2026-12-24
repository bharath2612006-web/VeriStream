"""Reproduce Phase 3.6 and probe temporal sampling without tuning."""
import csv
import io
import json
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np
import torch
from face_crop import FaceCrop
from phase36 import ARCHIVE, DETECTOR, T, labels_for, load, metrics, model_input, verify

CSV_SHA = "a36a231094b5f931611621c750ca0b0fa1532a15b507c7c3349a87c0536a4a50"


def indices(count):
    base = [k*(count-1)//7 for k in range(8)]
    extra = [(2*k+1)*count//16 for k in range(8)]
    if len(set(base+extra)) != 16:
        raise ValueError("Need 16 distinct frames")
    return base+extra


def decode(data, crop):
    with av.open(io.BytesIO(data)) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 2
        order = indices(stream.frames)
        frames, widths, sharpness = {}, [], []
        for i, frame in enumerate(video.decode(stream)):
            if i not in order:
                continue
            face = crop(frame)
            rgb = face.reformat(width=320, height=320, format="rgb24").to_ndarray()
            frames[i] = rgb
            if i in order[:8] and face is not frame:
                widths.append(face.width)
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                sharpness.append(cv2.Laplacian(gray, cv2.CV_32F).var())
    return np.stack([frames[i] for i in order]), len(widths), float(np.median(widths)), float(np.median(sharpness))


def summarize(rows):
    reports = {}
    for field in ("score", "extra", "combined"):
        reports[field] = metrics([dict(label=r["label"], score=r[field]) for r in rows], T)
    for label, pred, key in [(1,0,"miss"), (1,1,"hit"), (0,0,"correct_real"), (0,1,"false_alarm")]:
        group = [r for r in rows if r["label"] == label and (r["score"] >= T) == pred]
        if group:
            reports[key] = dict(count=len(group), below_010=sum(r["score"] < .1 for r in group),
                near_cutoff=sum(.38 <= r["score"] < T for r in group),
                any_base=sum(r["base_votes"] > 0 for r in group),
                any_16=sum(r["votes"] > 0 for r in group),
                combined_flips=sum((r["combined"] >= T) != pred for r in group),
                extra_flips=sum((r["extra"] >= T) != pred for r in group),
                median={k:float(np.median([r[k] for r in group])) for k in ("score","width","sharpness")})
    return reports


@torch.inference_mode()
def run(archive, out):
    assets = Path("artifacts/ffpp")
    source = assets/"phase36/predictions.csv"
    verify(source, CSV_SHA)
    verify(archive, ARCHIVE)
    verify(assets/"yunet.onnx", DETECTOR)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model = load(assets/"phase34")
    local = threading.local()

    def sample(data):
        if not hasattr(local, "crop"):
            local.crop = FaceCrop(assets/"yunet.onnx")
        return decode(data, local.crop)

    with source.open() as f:
        prior = list(csv.DictReader(f))
    out.mkdir(exist_ok=False)
    rows = []
    with zipfile.ZipFile(archive) as z, ThreadPoolExecutor(3) as pool, (out/"audit.csv").open("x", newline="") as f:
        meta = json.loads(z.read("metadata.json"))
        labels = labels_for(meta, z.namelist())
        for start in range(0,len(prior),12):
            batch = prior[start:start+12]
            samples = list(pool.map(sample, [z.read(r["path"]) for r in batch]))
            for j in range(0,len(batch),2):
                pair = samples[j:j+2]
                x = model_input(torch.from_numpy(np.concatenate([s[0] for s in pair])).permute(0,3,1,2),"cuda")
                with torch.autocast("cuda",dtype=torch.float16):
                    logits = model(x).float().reshape(-1,16,2).cpu()
                if not torch.isfinite(logits).all():
                    raise ValueError("Invalid logits")
                for r, s, l in zip(batch[j:j+2], pair, logits, strict=True):
                    name = r["path"]
                    a,b,c = [v.mean(0).softmax(0)[1].item() for v in (l[:8],l[8:],l)]
                    votes = l.softmax(1)[:,1] >= T
                    row = dict(path=name, source=meta[name].get("original") or name, label=labels[name],
                        score=float(r["score"]), replay=a, extra=b, combined=c,
                        base_votes=int(votes[:8].sum()), votes=int(votes.sum()),
                        faces=s[1], width=s[2], sharpness=s[3])
                    if not rows:
                        writer = csv.DictWriter(f,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    rows.append(row)
            f.flush()
            print(len(rows), flush=True)
    result = summarize(rows)
    result["replay_changes"] = sum((r["score"] >= T) != (r["replay"] >= T) for r in rows)
    result["max_delta"] = max(abs(r["score"]-r["replay"]) for r in rows)
    (out/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result)


if __name__ == "__main__":
    run(*map(Path,sys.argv[1:]))
