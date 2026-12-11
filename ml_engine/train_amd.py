"""Run the full c23 original/Deepfakes baseline on one ROCm GPU."""

import argparse
import json
from pathlib import Path

import torch

from ff_manifest import build_rows
from video_baseline import run


def check_training_data(dataset, splits):
    rows = build_rows(dataset, splits)
    available = {(split, label, ids) for _, label, ids, split in rows}
    for split in ("train", "val"):
        expected = set()
        for a, b in json.loads((splits / f"{split}.json").read_text()):
            expected.update([(split, "real", a), (split, "real", b),
                             (split, "manipulated", f"{a}_{b}"), (split, "manipulated", f"{b}_{a}")])
        missing = expected - available
        if missing:
            raise ValueError(f"{split}: missing {len(missing)} expected c23 clips, e.g. {min(missing)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset", "splits", "output", "local_selection"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("A ROCm-enabled PyTorch environment with a visible AMD GPU is required")
    check_training_data(args.dataset, args.splits)
    size = json.loads(args.local_selection.read_text())["image_size"]
    if size not in (160, 320):
        parser.error("Invalid local resolution selection")
    print(f"GPU: {torch.cuda.get_device_name(0)}, ROCm: {torch.version.hip}, resolution: {size}", flush=True)
    run(args.dataset, args.splits, args.output, validation_only=True, epochs=args.epochs, image_size=size)
