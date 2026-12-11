import json
import unittest
from unittest.mock import Mock, patch

import fakeredis

from queue_worker import Worker, failed, submit_preview


def sample_job():
    return dict(schema_version="1.0-preview", job_id="test-012", media_id="ffpp-012",
                media_type="video", storage_bucket="uploads", object_key="ffpp/012.mp4",
                analysis_options=dict(video_detection=True, audio_detection=False,
                                      generate_heatmaps=False, generate_embeddings=False))


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.broker = fakeredis.FakeRedis()
        self.storage = Mock()
        self.worker = Worker(self.broker, self.storage, "uploads", "http://localhost/analyze")

    def enqueue(self, job):
        self.broker.xadd(self.worker.jobs, {"payload": json.dumps(job)})
        self.assertTrue(self.worker.step(block_ms=10))

    def test_duplicate_and_conflict(self):
        job = sample_job()
        with patch.object(self.worker, "analyze", return_value=failed("video_unreadable")) as analyze:
            self.enqueue(job)
            self.enqueue(job)
            self.enqueue(dict(job, media_id="other"))
        analyze.assert_called_once()
        self.assertEqual(self.broker.xlen(self.worker.results), 1)
        self.assertEqual(self.broker.xrange(self.worker.invalid)[0][1][b"reason"], b"job_id_conflict")
        self.assertEqual(self.broker.xpending(self.worker.jobs, self.worker.group)["pending"], 0)

    def test_invalid_request(self):
        self.broker.xadd(self.worker.jobs, {"payload": b"\xff"})
        self.worker.step()
        self.assertEqual(self.broker.xlen(self.worker.invalid), 1)
        self.assertFalse(self.storage.get_object.called)

    def test_rejects_unapproved_bucket(self):
        self.enqueue(dict(sample_job(), storage_bucket="other"))
        payload = json.loads(self.broker.xrange(self.worker.results)[0][1][b"payload"])
        self.assertEqual(payload["result"], failed("media_unavailable"))
        self.assertFalse(self.storage.get_object.called)

    def test_busy_retries_and_reads_object_only_once(self):
        body = Mock()
        body.read.return_value = b"abc"
        self.storage.get_object.return_value = {"Body": body, "ContentLength": 3}
        with patch("queue_worker.submit_preview", return_value=failed("worker_busy")) as post, \
             patch("queue_worker.time.sleep"):
            self.assertEqual(self.worker.analyze(sample_job()), failed("worker_busy"))
        self.assertEqual(post.call_count, 3)
        self.storage.get_object.assert_called_once()
        body.close.assert_called_once()

    def test_status_mismatch_is_upstream_failure(self):
        with patch("queue_worker.http.client.HTTPConnection") as http:
            reply = http.return_value.getresponse.return_value
            reply.status = 429
            reply.read.return_value = json.dumps(failed("video_unreadable")).encode()
            self.assertEqual(submit_preview("http://localhost/analyze", b"mp4"),
                             failed("preview_unavailable"))

    def test_different_combined_score_is_rejected(self):
        result = dict(status="completed", model_version="efficientnet-b0-320-v1-preview",
                      is_mock=False, assessment="experimental_video_score", prediction=None,
                      video_fake_score=0.4, combined_fake_score=0.8, audio_fake_score=None,
                      audio_status="no_track")
        with patch("queue_worker.http.client.HTTPConnection") as http:
            reply = http.return_value.getresponse.return_value
            reply.status = 200
            reply.read.return_value = json.dumps(result).encode()
            self.assertEqual(submit_preview("http://localhost/analyze", b"mp4"),
                             failed("preview_unavailable"))

    def test_oversized_media_skips_download(self):
        body = Mock()
        self.storage.get_object.return_value = {"Body": body, "ContentLength": 33 * 1024**2}
        self.assertEqual(self.worker.analyze(sample_job()), failed("video_too_large"))
        body.read.assert_not_called()
        body.close.assert_called_once()
