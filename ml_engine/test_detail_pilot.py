import unittest

import numpy as np
import torch

from detail_pilot import fit_detail, texture_features


class DetailTests(unittest.TestCase):
    def test_flat_and_checkerboard_frames(self):
        flat = np.full((40, 40), 255, dtype=np.uint8)
        checker = (np.indices(flat.shape).sum(axis=0) % 2 * 255).astype(np.uint8)
        np.testing.assert_array_equal(texture_features(flat), np.ones(63))
        np.testing.assert_array_equal(texture_features(checker), np.zeros(63))

    def test_constant_columns_and_score_direction(self):
        x = torch.tensor([[0., 1.], [1., 1.], [3., 1.], [4., 1.]])
        mean, scale, weights = fit_detail(x, torch.tensor([0., 0., 1., 1.]))
        scores = ((x - mean) / scale) @ weights
        self.assertTrue(torch.isfinite(scores).all())
        self.assertLess(scores[1], 0)
        self.assertGreater(scores[2], 0)
