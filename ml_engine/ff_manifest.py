"""Index a local FaceForensics++ c23 Deepfakes subset using official splits."""

import argparse
import csv
import json
import sys
from pathlib import Path


def build_rows(root, splits):
    membership = {}
    for split in ("train", "val", "test"):
        pairs = json.loads((splits / f"{split}.json").read_text(encoding="utf-8"))
        for pair in pairs:
            if len(pair) != 2 or not all(isinstance(i, str) and i.isdigit() for i in pair):
                raise ValueError(f"Invalid source pair in {split}: {pair!r}")
            for clip_id in pair:
                if clip_id in membership:
                    raise ValueError(f"Repeated source ID in splits: {clip_id}")
                membership[clip_id] = split

    rows = []
    for label, folder in (
        ("real", "original_sequences/youtube/c23/videos"),
        ("manipulated", "manipulated_sequences/Deepfakes/c23/videos"),
    ):
        files = sorted((root / folder).glob("*.mp4"))
        if not files:
            raise ValueError(f"No MP4 files under {folder}")
        for path in files:
            ids = path.stem.split("_")
            expected = 1 if label == "real" else 2
            if len(ids) != expected or any(i not in membership for i in ids):
                raise ValueError(f"Unrecognized source IDs: {path.name}")
            if len({membership[i] for i in ids}) != 1:
                raise ValueError(f"Sources cross splits: {path.name}")
            rows.append((path.relative_to(root).as_posix(), label, path.stem, membership[ids[0]]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("splits", type=Path)
    args = parser.parse_args()
    rows = build_rows(args.dataset, args.splits)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("path", "label", "source_ids", "split"))
    writer.writerows(rows)
