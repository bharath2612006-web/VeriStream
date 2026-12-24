import csv
import io
import json
import os
import unittest
import zipfile
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from phase312 import enrich, stats
import v1_preview as api


class Preview39(unittest.TestCase):
    def test_revision(self):
        self.assertEqual(api.checkpoint_label(api.PHASE39_SHA),"phase39-epoch3")
        self.assertNotEqual(api.PHASE39,api.PHASE22)

    def test_transition_and_boundary(self):
        rows = [enrich(dict(path="a",label=y,phase34=a,phase39=b,prediction=int(b>=.48),
                            face_frames=8),"dfdc") for y,a,b in [
                                ("1",.48,.47),("0",.48,.48),("1",.1,.5),("0",.1,.49)]]
        report = stats(rows)
        self.assertEqual(report["web_changes"],2)
        self.assertEqual(report["miss"]["new"],1)
        self.assertEqual(report["miss"]["corrected"],1)
        self.assertEqual(report["alarm"]["persistent"],1)
        self.assertEqual(report["alarm"]["web_errors"],0)

    @unittest.skipUnless(os.getenv("VS_PHASE311_SMOKE"),"private local checkpoint and test clips")
    def test_live_model(self):
        from queue_worker import HTTP, RESPONSE, Worker
        from test_queue_worker import sample_job
        import fakeredis

        assets = api.ASSETS
        with (assets/"phase310-results/ffpp.csv").open() as f:
            scores = {r["path"]:float(r["phase39"]) for r in csv.DictReader(f)}
        with TestClient(api.app) as client, zipfile.ZipFile(assets/"phase23-test.zip") as z:
            def post(blob):
                response = client.post("/analyze",content=blob,headers={"Content-Type":"video/mp4"})
                HTTP[response.status_code].validate(response.json())
                return response
            for name in ["real/114.mp4","deepfakes/012_026.mp4"]:
                reply = post(z.read(name))
                self.assertEqual(reply.status_code,200)
                self.assertEqual(reply.headers["X-VeriStream-Checkpoint"],"phase39-epoch3")
                result = reply.json()
                self.assertFalse(result["is_mock"])
                self.assertAlmostEqual(result["video_fake_score"],scores[name],delta=.002)
                self.assertEqual(result["audio_status"],"no_track")
                self.assertIsNone(result["audio_fake_score"])
            bad = post(b"broken")
            self.assertEqual(bad.status_code,422)
            self.assertIsNone(bad.json()["video_fake_score"])
            self.assertEqual(bad.json()["error"]["code"],"video_unreadable")
            broker, storage = fakeredis.FakeRedis(), Mock()
            worker = Worker(broker,storage,"uploads","http://localhost/analyze")
            clip = z.read("real/012.mp4")
            storage.get_object.return_value = {"Body":io.BytesIO(clip),"ContentLength":len(clip)}
            with patch("queue_worker.submit_preview",side_effect=lambda url,media:post(media).json()):
                broker.xadd(worker.jobs,{"payload":json.dumps(sample_job())})
                worker.step(block_ms=10)
            payload = json.loads(broker.xrange(worker.results)[0][1][b"payload"])
            RESPONSE.validate(payload)
            self.assertAlmostEqual(payload["result"]["video_fake_score"],scores["real/012.mp4"],delta=.002)
