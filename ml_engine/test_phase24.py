import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from v1_preview import analyze, checkpoint_label, PHASE22_SHA, PHASE22, SIZE


class Phase24Tests(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(checkpoint_label(PHASE22_SHA), PHASE22)

    @patch("v1_preview.subprocess.run")
    def test_eight_frames(self, run):
        run.return_value.stdout = bytes(1 + 8 * SIZE * SIZE * 3)
        def model(x):
            self.assertEqual(tuple(x.shape), (8,3,320,320))
            return torch.tensor([[0., 1.]]*7 + [[0., -7.]])
        result = analyze("input.mp4", model, torch.device("cpu"), Path("yunet.onnx"))
        self.assertEqual(result["video_fake_score"], 0.5)
        self.assertEqual(result["audio_status"], "no_track")
        self.assertIsNone(result["audio_fake_score"])
        self.assertEqual(run.call_args.args[0][-1], "yunet.onnx")

    @patch("v1_preview.subprocess.run")
    def test_truncated_decode(self, run):
        run.return_value.stdout = bytes(1 + 4 * SIZE * SIZE * 3)
        response = analyze("input.mp4", None, None, Path("yunet.onnx"))
        self.assertEqual(response.status_code, 422)
        self.assertIn(b'"video_fake_score":null', response.body)
