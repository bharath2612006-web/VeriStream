"""Score the validation-selected full-frame checkpoint on available official test clips."""

import argparse
import csv
import json
from pathlib import Path

import torch
from torchvision.models import efficientnet_b0

from ff_manifest import build_rows
from video_baseline import model_input, summarize
from video_smoke import sample_clip


def choose_run(runs):
    reports = [(path, json.loads((path / "metrics.json").read_text())) for path in runs]
    return min(reports, key=lambda item: (min(item[1]["validation_loss"]), item[1]["image_size"]))


def run(dataset, splits, runs, output):
    path, report = choose_run(runs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(path / "baseline.pt", map_location=device, weights_only=True)
    size = checkpoint["image_size"]
    if size != report["image_size"] or checkpoint["epoch"] != report["selected_epoch"] or checkpoint["face_crop"]:
        raise ValueError("Selected checkpoint and full-frame validation report disagree")
    model = efficientnet_b0(weights=None, num_classes=2).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    results = []
    with torch.inference_mode():
        for relative, label, _, split in build_rows(dataset, splits):
            if split == "test":
                frames, _, _ = sample_clip(dataset / relative, image_size=size)
                pixels = frames.mul_(255).round_().to(torch.uint8)
                pred = model(model_input(pixels, device)).mean(0).softmax(0)[1].item()
                results.append((relative, int(label == "manipulated"), pred))
    _, labels, scores = zip(*results)
    summary = dict(run=path.name, image_size=size, epoch=checkpoint["epoch"],
                   clips=len(results), threshold=0.5, test=summarize(labels, scores))
    output.mkdir(parents=True, exist_ok=False)
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("path", "label", "manipulated_probability"))
        writer.writerows(results)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset", "splits", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    run(**vars(parser.parse_args()))
