import json
import tempfile
import unittest
from pathlib import Path

import torch
from torchvision.transforms.functional import normalize

from evaluate_resolution import choose_run
from train_amd import check_training_data
from video_baseline import model_input


class ResolutionTests(unittest.TestCase):
    def test_compact_pixels_preserve_normalization(self):
        pixels = torch.arange(256, dtype=torch.uint8).reshape(1, 1, 16, 16).repeat(4, 3, 1, 1)
        expected = normalize(pixels.float() / 255, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        torch.testing.assert_close(model_input(pixels, "cpu"), expected)

    def test_selection_uses_lowest_validation_loss(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for size, losses in [(160, [0.8, 0.9]), (320, [0.9, 0.7])]:
                path = Path(folder) / str(size)
                path.mkdir()
                (path / "metrics.json").write_text(json.dumps(dict(image_size=size, validation_loss=losses)))
                paths.append(path)
            self.assertEqual(choose_run(paths)[0], paths[1])

    def test_full_run_requires_both_directions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split, pairs in (("train", [["123", "456"]]), ("val", []), ("test", [])):
                (root / f"{split}.json").write_text(json.dumps(pairs))
            originals = root / "original_sequences/youtube/c23/videos"
            edits = root / "manipulated_sequences/Deepfakes/c23/videos"
            for directory in (originals, edits):
                directory.mkdir(parents=True)
            for name in ("123", "456"):
                (originals / f"{name}.mp4").touch()
            (edits / "123_456.mp4").touch()
            with self.assertRaisesRegex(ValueError, "missing 1"):
                check_training_data(root, root)
            (edits / "456_123.mp4").touch()
            check_training_data(root, root)
