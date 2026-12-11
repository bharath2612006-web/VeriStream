"""Opt-in smoke test with real Redis and inference, and an in-memory S3 fixture."""

import json
import os
import unittest
import uuid
from pathlib import Path

import boto3
import redis
from moto import mock_aws

from queue_worker import RESPONSE, Worker
from test_queue_worker import sample_job


@unittest.skipUnless(os.getenv("VERISTREAM_SMOKE_REDIS_URL"), "requires an isolated Redis and running preview")
class LiveQueueTest(unittest.TestCase):
    @mock_aws
    def test_original_012(self):
        broker = redis.Redis.from_url(os.environ["VERISTREAM_SMOKE_REDIS_URL"])
        storage = boto3.client("s3", region_name="us-east-1")
        storage.create_bucket(Bucket="uploads")
        prefix = "veristream:smoke:" + uuid.uuid4().hex
        preview = os.getenv("VERISTREAM_PREVIEW_URL", "http://127.0.0.1:8766/analyze")
        worker = Worker(broker, storage, "uploads", preview, prefix)
        job = sample_job()
        clip = Path(os.environ["VERISTREAM_SMOKE_CLIP"])
        storage.put_object(Bucket="uploads", Key=job["object_key"], Body=clip.read_bytes())
        try:
            entry_id = broker.xadd(worker.jobs, {"payload": json.dumps(job)})
            # Exercise restart recovery: another consumer received the message and disappeared.
            broker.xreadgroup(worker.group, "previous-worker", {worker.jobs: ">"}, count=1)
            broker.xclaim(worker.jobs, worker.group, "previous-worker", 0, [entry_id], idle=310000)
            self.assertTrue(worker.step())
            message = json.loads(broker.xrange(worker.results)[0][1][b"payload"])
            RESPONSE.validate(message)
            self.assertEqual((message["job_id"], message["media_id"]), (job["job_id"], job["media_id"]))
            result = message["result"]
            self.assertEqual(result["status"], "completed")
            self.assertIs(result["is_mock"], False)
            self.assertEqual(result["audio_status"], "no_track")
            self.assertAlmostEqual(result["video_fake_score"], 0.5388802289962769, places=5)
            broker.xadd(worker.jobs, {"payload": json.dumps(job)})
            worker.step()
            self.assertEqual(broker.xlen(worker.results), 1)
            self.assertEqual(broker.xpending(worker.jobs, worker.group)["pending"], 0)
            print(json.dumps(message))
        finally:
            for key in broker.scan_iter(match=prefix + ":*"):
                broker.delete(key)
