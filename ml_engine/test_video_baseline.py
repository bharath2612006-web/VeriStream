import unittest

import torch

from video_baseline import matched_batches, summarize


class MetricTests(unittest.TestCase):
    def test_batches_pair_each_real_with_its_edit_once(self):
        clips = [(path, label, None) for path, label in
                 (("123_456.mp4", 1), ("456.mp4", 0), ("456_123.mp4", 1), ("123.mp4", 0))]
        batches = matched_batches(clips, torch.Generator().manual_seed(42))
        self.assertEqual(sorted(batches), [[1, 2], [3, 0]])

    def test_matching_rejects_incomplete_pairs(self):
        with self.assertRaisesRegex(ValueError, "original and a manipulation"):
            matched_batches([("123.mp4", 0, None)], torch.Generator())

    def test_threshold_and_ties(self):
        result = summarize([0, 1, 0, 1], [0.2, 0.2, 0.5, 0.8])
        self.assertEqual(result, dict(accuracy=0.5, roc_auc=0.625, tp=1, fp=1, tn=1, fn=1))

    def test_requires_both_classes(self):
        with self.assertRaises(ValueError):
            summarize([1], [0.9])
