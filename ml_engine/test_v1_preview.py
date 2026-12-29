import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
from fastapi.testclient import TestClient
from PIL import Image

from preview_decode import decode, SIZE
from v1_preview import app


class PreviewTests(unittest.TestCase):
    def test_checkpoint_identity(self):
        from v1_preview import checkpoint_label, CHECKSUM, PHASE1_SHA
        self.assertEqual(checkpoint_label(CHECKSUM), "local-pilot")
        self.assertEqual(checkpoint_label(PHASE1_SHA), "phase1-epoch6")
        with self.assertRaises(RuntimeError):
            checkpoint_label("0" * 64)

    def test_mp4_with_audio_stream(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.mp4"
            with av.open(str(path), "w") as out:
                video = out.add_stream("libx264", rate=4)
                video.width = video.height = 32
                sound = out.add_stream("aac", rate=8000)
                for i in range(4):
                    frame = av.VideoFrame.from_image(Image.new("RGB", (32, 32), (i * 40,) * 3))
                    for packet in video.encode(frame):
                        out.mux(packet)
                for packet in video.encode():
                    out.mux(packet)
                audio = av.AudioFrame(format="s16", layout="mono", samples=1024)
                audio.planes[0].update(bytes(audio.planes[0].buffer_size))
                audio.sample_rate = 8000
                for packet in list(sound.encode(audio)) + list(sound.encode()):
                    out.mux(packet)
            raw = decode(path)
            self.assertEqual((raw[0], len(raw)), (1, 1 + 4 * SIZE * SIZE * 3))

    def test_rejects_wrong_type_and_oversize(self):
        import asyncio
        app.state.busy = asyncio.Lock()
        client = TestClient(app)
        self.assertEqual(client.post("/analyze", json={}).status_code, 415)
        with patch("v1_preview.MAX_BYTES", 4):
            response = client.post("/analyze", content=b"12345",
                                   headers={"content-type": "video/mp4"})
        self.assertEqual(response.status_code, 413)
        self.assertIsNone(response.json()["video_fake_score"])
