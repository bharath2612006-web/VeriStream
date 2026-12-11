"""Train and evaluate a small frame-based EfficientNet pilot on trusted c23 clips."""

import argparse
import csv
import json
from pathlib import Path

import torch
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
from torchvision.transforms.functional import normalize

from ff_manifest import build_rows
from video_smoke import sample_clip


def summarize(labels, scores):
    positive = [s for y, s in zip(labels, scores, strict=True) if y]
    negative = [s for y, s in zip(labels, scores, strict=True) if not y]
    if not positive or not negative:
        raise ValueError("Each evaluation split needs both classes")
    tp = sum(s >= 0.5 for s in positive)
    fp = sum(s >= 0.5 for s in negative)
    tn, fn = len(negative) - fp, len(positive) - tp
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return dict(accuracy=(tp + tn) / len(labels), roc_auc=wins / (len(positive) * len(negative)),
                tp=tp, fp=fp, tn=tn, fn=fn)


def model_input(pixels, device):
    return normalize(pixels.to(device, dtype=torch.float32).div_(255),
                     [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def predict(model, frames, device):
    # Average the four frame logits before computing the clip probability.
    model.eval()
    with torch.inference_mode():
        return torch.stack([model(model_input(x, device)).mean(0).cpu() for x in frames])


def matched_batches(clips, generator):
    """Match the manipulated clip to its original target sequence."""
    pairs = {}
    for index, (path, label, _) in enumerate(clips):
        target = Path(path).stem.split("_")[0]
        pair = pairs.setdefault(target, {})
        if label in pair:
            raise ValueError(f"Duplicate class for target {target}")
        pair[label] = index
    if any(set(pair) != {0, 1} for pair in pairs.values()):
        raise ValueError("Matched training requires an original and a manipulation per target")
    ordered = list(pairs.values())
    return [[ordered[i][0], ordered[i][1]] for i in torch.randperm(len(ordered), generator=generator)]


def run(dataset, splits, output, face_crop=None, validation_only=False,
        comparison=None, previous_files=None, epochs=3, matched=False, manifest=None, image_size=160):
    if (comparison is None) != (previous_files is None):
        raise ValueError("Supply both previous checkpoint and pilot file list")
    if epochs < 1:
        raise ValueError("At least one epoch is required")
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_splits = ("val", "confirmation") if comparison else ("val",)
    if not validation_only:
        eval_splits += ("test",)
    previous_paths = set(previous_files.read_text().splitlines()) if previous_files else set()
    previous_ids = {i for path in previous_paths for i in Path(path).stem.split("_")}
    data = {s: [] for s in ("train", *eval_splits)}
    crop = None
    coverage = {s: {"detected": 0, "sampled": 0} for s in data}
    if face_crop:
        from face_crop import FaceCrop
        crop = FaceCrop(face_crop)
    rows = build_rows(dataset, splits)
    if manifest:
        selected_paths = set(manifest.read_text().splitlines())
        if not selected_paths.issubset({row[0] for row in rows}):
            raise ValueError("Experiment manifest contains missing clips")
        rows = [row for row in rows if row[0] in selected_paths]
    for relative, label, _, split in rows:
        if comparison and split == "val" and relative not in previous_paths:
            if previous_ids.intersection(Path(relative).stem.split("_")):
                raise ValueError(f"New validation clip overlaps a previous source: {relative}")
            split = "confirmation"
        if split not in data:
            continue
        hits = crop.hits if crop else 0
        frames, _, _ = sample_clip(dataset / relative, crop, image_size)
        if crop:
            coverage[split]["detected"] += crop.hits - hits
            coverage[split]["sampled"] += len(frames)
        frames = frames.mul_(255).round_().to(torch.uint8)
        data[split].append((relative, int(label == "manipulated"), frames))
        decoded = sum(len(clips) for clips in data.values())
        if decoded % 64 == 0:
            print(f"Decoded {decoded} clips", flush=True)
    for split, clips in data.items():
        if {y for _, y, _ in clips} != {0, 1}:
            raise ValueError(f"Missing class in {split}")
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 2)
    model.features[:-2].requires_grad_(False)
    model.to(device)
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=0.0001)
    loss_fn = torch.nn.CrossEntropyLoss()
    best_loss = float("inf")
    history = []
    val_labels = torch.tensor([y for _, y, _ in data["val"]])
    checkpoint = output / "baseline.pt"
    generator = torch.Generator().manual_seed(42)
    for epoch in range(1, epochs + 1):
        model.eval()  # Keep pretrained batch statistics fixed with small batches.
        model.classifier.train()
        batches = (matched_batches(data["train"], generator) if matched
                   else torch.randperm(len(data["train"])).split(2))
        for batch in batches:
            clips = [data["train"][int(i)] for i in batch]
            frames = model_input(torch.cat([x for _, _, x in clips]), device)
            targets = torch.tensor([y for _, y, _ in clips], device=device)
            logits = model(frames).reshape(len(clips), 4, 2).mean(1)
            opt.zero_grad()
            loss = loss_fn(logits, targets)
            if matched:
                # The two clips share scene content. Prefer a higher fake score for the edit.
                evidence = logits[:, 1] - logits[:, 0]
                loss = loss + 0.5 * torch.nn.functional.softplus(evidence[0] - evidence[1])
            loss.backward()
            opt.step()
        logits = predict(model, [x for _, _, x in data["val"]], device)
        val_loss = loss_fn(logits, val_labels).item()
        history.append(val_loss)
        print(f"Epoch {epoch}: validation loss {val_loss:.5f}", flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(dict(model=model.state_dict(), epoch=epoch, face_crop=bool(crop),
                            image_size=image_size), checkpoint)
    selected = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(selected["model"])
    report = dict(selected_epoch=selected["epoch"], validation_loss=history,
                  counts={k: len(v) for k, v in data.items()}, threshold=0.5,
                  epochs=epochs, matched=matched, seed=42, image_size=image_size)
    if crop:
        report["face_crop_coverage"] = coverage
    reference = None
    if comparison:
        reference = efficientnet_b0(weights=None, num_classes=2).to(device)
        saved = torch.load(comparison, map_location=device, weights_only=True)
        if bool(saved.get("face_crop")) != bool(crop) or saved.get("image_size", 160) != image_size:
            raise ValueError("Reference checkpoint uses different preprocessing")
        reference.load_state_dict(saved["model"])
        report["reference"] = {}
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["split", "path", "label", "manipulated_probability"]
        writer.writerow(header + (["reference_probability"] if reference else []))
        for split in eval_splits:
            paths, labels, frames = zip(*data[split])
            scores = predict(model, frames, device).softmax(1)[:, 1].tolist()
            report[split] = summarize(labels, scores)
            if reference:
                original = predict(reference, frames, device).softmax(1)[:, 1].tolist()
                report["reference"][split] = summarize(labels, original)
                writer.writerows((split, *row) for row in zip(paths, labels, scores, original))
            else:
                writer.writerows((split, p, y, s) for p, y, s in zip(paths, labels, scores))
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "splits", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--face-crop", type=Path, metavar="YUNET_ONNX")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--comparison", type=Path, help="Previous baseline checkpoint")
    parser.add_argument("--previous-files", type=Path, help="Previous pilot's relative clip paths")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--matched", action="store_true")
    parser.add_argument("--manifest", type=Path, help="Restrict run to these relative clip paths")
    parser.add_argument("--image-size", type=int, choices=(160, 320), default=160)
    args = parser.parse_args()
    run(args.dataset, args.splits, args.output, args.face_crop, args.validation_only,
        args.comparison, args.previous_files, args.epochs, args.matched, args.manifest, args.image_size)
