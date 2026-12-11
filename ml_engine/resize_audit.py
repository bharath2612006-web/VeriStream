"""Measure original/edit RGB differences through the full-frame resizing path."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

import av
import numpy as np

from face_crop import FaceCrop
from ff_manifest import build_rows


def sampled(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        n = stream.frames
        if n < 4:
            raise ValueError(f"Too few frames: {path}")
        indices = {i * (n - 1) // 3 for i in range(4)}
        result = [(i, f) for i, f in enumerate(container.decode(stream)) if i in indices]
        if len(result) != 4:
            raise ValueError(f"Incomplete clip: {path}")
        return n, result


def regional_mae(original, edit, bounds, size):
    w, h = original.width, original.height
    dw, dh = (w, h) if size is None else (size, size)
    def image(frame):
        return frame.reformat(width=dw, height=dh, format="rgb24").to_ndarray()
    diff = np.abs(image(original).astype(np.int16) - image(edit))
    x, y, r, b = bounds
    face = diff[y * dh // h:math.ceil(b * dh / h), x * dw // w:math.ceil(r * dw / w)]
    if not face.size or face.size == diff.size:
        raise ValueError("Need both face and background pixels")
    face_sum = int(face.sum())
    return face_sum / face.size, (int(diff.sum()) - face_sum) / (diff.size - face.size)


def run(dataset, splits, weights, output):
    detector = FaceCrop(weights)
    training = [row for row in build_rows(dataset, splits) if row[3] == "train"]
    originals = {ids: dataset / path for path, label, ids, _ in training if label == "real"}
    edits = [(path, ids) for path, label, ids, _ in training if label == "manipulated"]
    records, skipped = [], Counter()
    for k, (path, ids) in enumerate(edits, 1):
        n, original = sampled(originals[ids.split("_")[0]])
        m, edit = sampled(dataset / path)
        if n != m:
            skipped["unequal_clip_lengths"] += 4
            continue
        for (i, a), (j, b) in zip(original, edit, strict=True):
            if (i != j or (a.width, a.height) != (b.width, b.height) or
                    a.pts is None or b.pts is None or a.pts * a.time_base != b.pts * b.time_base):
                skipped["alignment"] += 1
                continue
            bounds = detector.bounds(a)
            if bounds is None:
                skipped["missing_face"] += 1
                continue
            row = dict(edit=ids, frame=i, width=a.width, height=a.height)
            for name, size in (("native", None), ("160", 160), ("320", 320)):
                row["face_" + name], row["background_" + name] = regional_mae(a, b, bounds, size)
            records.append(row)
        if k % 24 == 0:
            print(f"Processed {k}/{len(edits)} edits", flush=True)
    if not records:
        raise ValueError(f"No aligned frames with detected faces: {skipped}")
    summary = dict(training_edits=len(edits), measured=len(records), skipped=dict(skipped))
    for region in ("face", "background"):
        native = region + "_native"
        summary[region] = {}
        for size in ("native", "160", "320"):
            key = region + "_" + size
            ratios = [r[key] / r[native] for r in records if r[native] > 0]
            summary[region][size] = dict(median_mae=median(r[key] for r in records),
                                         median_ratio=median(ratios) if ratios else None)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "frames.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset", "splits", "weights", "output"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
