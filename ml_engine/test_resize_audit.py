import unittest

import av
import numpy as np

from resize_audit import regional_mae


class RegionTests(unittest.TestCase):
    def test_channel_intensity_and_background_exclusion(self):
        rgb = np.full((16, 32, 3), 200, dtype=np.uint8)
        changed = rgb.copy()
        changed[4:12, 4:12] = 10
        a, b = [av.VideoFrame.from_ndarray(im, format="rgb24") for im in (rgb, changed)]
        self.assertEqual(regional_mae(a, b, (4, 4, 12, 12), None), (190, 0))

    def test_uniform_difference_survives_resize(self):
        a, b = [av.VideoFrame.from_ndarray(np.full((32, 64, 3), v, dtype=np.uint8),
                                          format="rgb24") for v in (20, 40)]
        self.assertEqual(regional_mae(a, b, (9, 7, 25, 22), 16), (20, 20))
