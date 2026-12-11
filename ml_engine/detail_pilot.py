"""Add a native-resolution texture score to the full-frame baseline on trusted clips."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.models import efficientnet_b0
from torchvision.transforms.functional import normalize

from ff_manifest import build_rows
from video_baseline import summarize
from video_smoke import sample_clip


def texture_features(gray):
    pixels = gray.astype(np.int16)
    center = pixels[1:-1, 1:-1]
    lap = abs(4 * center - pixels[:-2, 1:-1] - pixels[2:, 1:-1]
              - pixels[1:-1, :-2] - pixels[1:-1, 2:])
    features = []
    for row in np.array_split(lap, 3):
        for tile in np.array_split(row, 3, axis=1):
            features.extend((tile <= t).mean() for t in (0, 1, 2, 4, 8, 16, 32))
    return np.array(features, dtype=np.float32)


def fit_detail(features, labels):
    mean = features.mean(0)
    scale = features.std(0, unbiased=False).clamp_min(0.001)
    x = (features - mean) / scale
    # Balanced classes. Fit the contribution of detail to the log odds, with
    # regularization to control correlated neighboring tiles on the small pilot.
    w = torch.zeros(x.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=50, line_search_fn="strong_wolfe")

    def objective():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w, labels)
        loss = loss + 0.05 * w.square().sum()
        loss.backward()
        return loss

    opt.step(objective)
    return mean, scale, w.detach()


def run(dataset, splits, fresh_manifest, checkpoint, output):
    fresh = set(fresh_manifest.read_text().splitlines())
    rows = build_rows(dataset, splits)
    if not fresh or not fresh.issubset({p for p, _, _, s in rows if s == "val"}):
        raise ValueError("Fresh manifest must contain available official validation clips")
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = efficientnet_b0(weights=None, num_classes=2).to(device).eval()
    state = torch.load(checkpoint, weights_only=True, map_location=device)
    if state.get("face_crop"):
        raise ValueError("A full-frame checkpoint is required")
    model.load_state_dict(state["model"])
    training, evaluation = [], []
    for path, label, _, split in rows:
        if split != "train" and path not in fresh:
            continue
        details = []

        def collect(frame):
            details.append(texture_features(frame.to_ndarray(format="gray")))
            return frame

        frames, _, _ = sample_clip(dataset / path, collect)
        feature = torch.from_numpy(np.mean(details, axis=0))
        target = int(label == "manipulated")
        if split == "train":
            training.append((feature, target))
        else:
            with torch.inference_mode():
                frames = normalize(frames, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                logits = model(frames.to(device)).mean(0)
                evaluation.append((path, feature, target, float(logits[1] - logits[0])))
        if (len(training) + len(evaluation)) % 64 == 0:
            print(f"Processed {len(training) + len(evaluation)} clips", flush=True)
    x, y = zip(*training)
    if sum(y) * 2 != len(y):
        raise ValueError("Detail pilot assumes balanced training clips")
    mean, scale, w = fit_detail(torch.stack(x), torch.tensor(y, dtype=torch.float32))
    torch.save(dict(mean=mean, scale=scale, weight=w), output / "detail.pt")
    paths, features, labels, old_logits = zip(*evaluation)
    ref = torch.tensor(old_logits)
    combined = ref + ((torch.stack(features) - mean) / scale) @ w
    old_scores, new_scores = ref.sigmoid().tolist(), combined.sigmoid().tolist()
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("path", "label", "full_frame_probability", "combined_probability"))
        writer.writerows(zip(paths, labels, old_scores, new_scores))
    report = dict(train=len(training), fresh=len(fresh), threshold=0.5,
                  reference=summarize(labels, old_scores), combined=summarize(labels, new_scores))
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "splits", "fresh_manifest", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(**vars(args))
