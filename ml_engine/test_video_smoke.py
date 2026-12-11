import tempfile
import unittest
from pathlib import Path

import av
from PIL import Image

from video_smoke import sample_clip


class SamplingTest(unittest.TestCase):
    def test_four_samples_cover_clip_in_order(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ramp.mp4"
            with av.open(str(path), "w") as output:
                stream = output.add_stream("mpeg4", rate=6)
                stream.width = stream.height = 32
                for level in range(0, 240, 30):
                    frame = av.VideoFrame.from_image(Image.new("RGB", (32, 32), (level,) * 3))
                    for packet in stream.encode(frame):
                        output.mux(packet)
                for packet in stream.encode():
                    output.mux(packet)
            samples, count, audio = sample_clip(path)
            self.assertEqual((count, audio), (8, 0))
            self.assertEqual(tuple(samples.shape), (4, 3, 160, 160))
            levels = samples.mean((1, 2, 3)).tolist()
            for measured, expected in zip(levels, (0, 60, 120, 210)):
                self.assertAlmostEqual(measured * 255, expected, delta=5)
