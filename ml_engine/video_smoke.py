"""Exercise frame sampling, training and checkpoint reload on trusted dataset clips."""

import argparse
import csv
from pathlib import Path

import av
import torch
from torchvision.models import efficientnet_b0
from torchvision.transforms.functional import to_tensor

from ff_manifest import build_rows


def sample_clip(path, crop=None, image_size=160):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        expected = stream.frames
        if expected < 4:
            raise ValueError(f"Missing or insufficient frame count: {path}")
        indices = {i * (expected - 1) // 3 for i in range(4)}
        samples = []
        count = 0
        for index, frame in enumerate(container.decode(stream)):
            count += 1
            if index in indices:
                if crop is not None:
                    frame = crop(frame)
                image = frame.reformat(width=image_size, height=image_size, format="rgb24").to_image()
                samples.append(to_tensor(image))
        if count != expected or len(samples) != 4:
            raise ValueError(f"Incomplete decode: {path} ({count}/{expected})")
        return torch.stack(samples), count, len(container.streams.audio)


def run(dataset, splits, output):
    rows = build_rows(dataset, splits)
    output.mkdir(parents=True, exist_ok=True)
    training = []
    with (output / "decode.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("path", "label", "source_ids", "split", "frames", "audio_streams"))
        for relative, label, ids, split in rows:
            samples, count, audio = sample_clip(dataset / relative)
            writer.writerow((relative, label, ids, split, count, audio))
            if split == "train":
                training.append((samples, int(label == "manipulated")))
    if {label for _, label in training} != {0, 1}:
        raise ValueError("Smoke training needs both classes in the official training split")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = efficientnet_b0(weights=None, num_classes=2).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    for samples, label in training:
        optimizer.zero_grad()
        logits = model(samples.to(device)).mean(dim=0, keepdim=True)
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([label], device=device))
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite smoke training loss")
        loss.backward()
        optimizer.step()
    checkpoint = output / "efficientnet_b0_smoke.pt"
    torch.save(model.state_dict(), checkpoint)
    model.eval()
    probe = training[0][0].to(device)
    with torch.inference_mode():
        reference = model(probe)
        restored = efficientnet_b0(weights=None, num_classes=2).to(device).eval()
        restored.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        torch.testing.assert_close(restored(probe), reference)
    print(f"Decoded {len(rows)} clips. Ran {len(training)} training updates on {device}. Checkpoint reload passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "splits", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.dataset, args.splits, args.output)
