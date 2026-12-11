"""Redis Streams consumer for the VeriStream v1 preview contracts."""

import hashlib
import http.client
import json
import logging
import os
import socket
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import boto3
import redis
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError


CONTRACTS = Path(__file__).with_name("contracts_draft")
LIMIT = 32 * 1024 * 1024


def contract(name):
    return json.loads((CONTRACTS / name).read_text(encoding="utf-8"))


REQUEST = Draft202012Validator(contract("job-request.schema.json"))
RESPONSE = Draft202012Validator(contract("job-response.schema.json"))
HTTP = {int(code): Draft202012Validator(spec["content"]["application/json"]["schema"])
        for code, spec in contract("preview.openapi.json")["paths"]["/analyze"]["post"]["responses"].items()}


def failed(code):
    return dict(status="failed", error={"code": code}, prediction=None, video_fake_score=None,
                combined_fake_score=None, audio_fake_score=None)


def submit_preview(url, media):
    target = urlsplit(url)
    conn_type = {"http": http.client.HTTPConnection, "https": http.client.HTTPSConnection}[target.scheme]
    conn = conn_type(target.hostname, target.port, timeout=70)
    try:
        conn.request("POST", target.path, body=media, headers={"Content-Type": "video/mp4"})
        reply = conn.getresponse()
        raw = reply.read(16385)
        if reply.status not in HTTP or len(raw) > 16384:
            return failed("preview_unavailable")
        result = json.loads(raw)
        HTTP[reply.status].validate(result)
        if result["video_fake_score"] != result["combined_fake_score"]:
            return failed("preview_unavailable")
        return result
    except (OSError, http.client.HTTPException, ValueError, ValidationError, RecursionError):
        return failed("preview_unavailable")
    finally:
        conn.close()


class Worker:
    group = "ml-preview-v1"

    def __init__(self, broker, storage, bucket, preview_url, prefix="veristream:v1"):
        self.broker, self.storage = broker, storage
        self.bucket, self.preview_url = bucket, preview_url
        self.jobs, self.results, self.invalid, self.seen = [
            f"{prefix}:{suffix}" for suffix in ("jobs", "results", "invalid", "seen")]
        self.consumer = f"{socket.gethostname()}-{uuid.uuid4().hex}"
        self.cursor = "0-0"
        try:
            broker.xgroup_create(self.jobs, self.group, id="0-0", mkstream=True)
        except redis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def analyze(self, job):
        if job["storage_bucket"] != self.bucket:
            return failed("media_unavailable")
        media = None
        for attempt in range(3):
            if attempt:
                time.sleep(attempt)
            try:
                if media is None:
                    obj = self.storage.get_object(Bucket=self.bucket, Key=job["object_key"])
                    body = obj["Body"]
                    try:
                        if obj["ContentLength"] > LIMIT:
                            return failed("video_too_large")
                        data = body.read(LIMIT + 1)
                        if len(data) > LIMIT:
                            return failed("video_too_large")
                        if len(data) != obj["ContentLength"]:
                            raise OSError("Incomplete object")
                        media = data
                    finally:
                        body.close()
                result = submit_preview(self.preview_url, media)
            except ClientError as exc:
                result = failed("media_unavailable")
                if exc.response["ResponseMetadata"]["HTTPStatusCode"] in (403, 404):
                    return result
            except (OSError, BotoCoreError):
                result = failed("media_unavailable")
            if result.get("error", {}).get("code") not in (
                    "media_unavailable", "preview_unavailable", "worker_busy", "upload_timeout"):
                break
        return result

    def reject(self, entry_id, reason):
        with self.broker.pipeline() as pipe:
            pipe.xadd(self.invalid, {"source_id": entry_id, "reason": reason})
            pipe.xack(self.jobs, self.group, entry_id)
            pipe.execute()

    def process(self, entry_id, fields):
        try:
            job = json.loads(fields[b"payload"])
            REQUEST.validate(job)
        except (KeyError, ValueError, ValidationError, RecursionError):
            self.reject(entry_id, "invalid_request")
            return
        digest = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest().encode()
        key = self.seen + ":" + hashlib.sha256(json.dumps(job["job_id"]).encode()).hexdigest()
        envelope = None
        while True:
            with self.broker.pipeline() as pipe:
                try:
                    pipe.watch(key)
                    previous = pipe.get(key)
                    if previous is None and envelope is None:
                        pipe.unwatch()
                        envelope = {k: job[k] for k in ("schema_version", "job_id", "media_id")}
                        envelope["result"] = self.analyze(job)
                        RESPONSE.validate(envelope)
                        continue
                    pipe.multi()
                    if previous is None:
                        pipe.xadd(self.results, {"payload": json.dumps(envelope, allow_nan=False)})
                        pipe.set(key, digest)
                    elif previous != digest:
                        pipe.xadd(self.invalid, {"source_id": entry_id, "reason": "job_id_conflict"})
                    pipe.xack(self.jobs, self.group, entry_id)
                    pipe.execute()
                    return
                except redis.WatchError:
                    continue

    def step(self, block_ms=1000):
        claimed = self.broker.xautoclaim(self.jobs, self.group, self.consumer, 300000,
                                         start_id=self.cursor, count=1)
        self.cursor, entries = claimed[:2]
        if not entries:
            batch = self.broker.xreadgroup(self.group, self.consumer, {self.jobs: ">"},
                                           count=1, block=block_ms)
            if not batch:
                return False
            entries = batch[0][1]
        self.process(*entries[0])
        return True


def main():
    broker = redis.Redis.from_url(os.environ["VERISTREAM_REDIS_URL"])
    storage = boto3.client("s3", endpoint_url=os.environ["VERISTREAM_S3_ENDPOINT"],
                           config=Config(connect_timeout=5, read_timeout=10,
                                         retries={"total_max_attempts": 1},
                                         s3={"addressing_style": "path"}))
    worker = Worker(broker, storage, os.environ["VERISTREAM_BUCKET"],
                    os.getenv("VERISTREAM_PREVIEW_URL", "http://127.0.0.1:8766/analyze"),
                    os.getenv("VERISTREAM_QUEUE_PREFIX", "veristream:v1"))
    while True:
        try:
            worker.step()
        except (redis.ConnectionError, redis.TimeoutError):
            logging.warning("Redis unavailable; retrying")
            time.sleep(2)


if __name__ == "__main__":
    main()
