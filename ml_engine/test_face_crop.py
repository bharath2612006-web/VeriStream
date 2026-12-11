import unittest
from unittest.mock import patch

import av
import numpy as np

from face_crop import FaceCrop


class CropTests(unittest.TestCase):
    def setUp(self):
        with patch("face_crop.cv2.FaceDetectorYN") as factory:
            self.crop = FaceCrop("test.onnx")
        self.frame = av.VideoFrame.from_ndarray(np.zeros((80, 120, 3), dtype=np.uint8),
                                                format="rgb24")

    def test_no_face_uses_original_frame(self):
        self.crop.detector.detect.return_value = (0, None)
        self.assertIs(self.crop(self.frame), self.frame)
        self.assertEqual(self.crop.hits, 0)

    def test_largest_face_with_margin_clipped_at_edge(self):
        pixels = self.frame.to_ndarray(format="rgb24")
        pixels[:, :, 0] = np.arange(120)
        self.frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
        self.crop.detector.detect.return_value = (1, [(0, 0, 24, 24), (80, 0, 40, 40)])
        result = self.crop(self.frame).to_ndarray(format="rgb24")
        self.assertEqual(result.shape, (56, 56, 3))
        self.assertEqual(int(result[0, 0, 0]), 64)
        self.assertEqual(self.crop.hits, 1)
