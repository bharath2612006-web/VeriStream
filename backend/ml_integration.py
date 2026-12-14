"""Bridge platform records to the proposed Redis Streams v1 ML contract."""

import json
import os
import socket
import uuid

from sqlalchemy import select, update

PREFIX = os.getenv("VERISTREAM_QUEUE_PREFIX", "veristream:v1")
JOBS_STREAM = f"{PREFIX}:jobs"
RESULTS_STREAM = f"{PREFIX}:results"
RESULT_GROUP = "veristream-backend-v1"
PREVIEW_LIMIT = 32 * 1024 * 1024
CONSUMER = f"{socket.gethostname()}-{uuid.uuid4().hex}"
RESULT_CURSOR = "0-0"


def request_for(job, manifest):
    """Build the v1 preview request using the immutable platform object key."""
    return {
        "schema_version": "1.0-preview",
        "job_id": job,
        "media_id": job,
        "media_type": "video",
        "storage_bucket": os.getenv("VERISTREAM_BUCKET", "veristream-media"),
        "object_key": job,
        "analysis_options": {
            "video_detection": True,
            "audio_detection": False,
            "generate_heatmaps": False,
            "generate_embeddings": False,
        },
    }


def unavailable(reason):
    return {
        "source": "ml_preview",
        "is_mock": False,
        "description": reason,
        "inference_status": "unavailable",
        "video_fake_score": None,
        "audio_fake_score": None,
        "prediction": None,
    }


def enqueue(job, manifest):
    """Publish an eligible uploaded video, returning (queued, UI result)."""
    if manifest.get("media_type") != "video/mp4":
        return False, unavailable(
            "The connected preview analyzes H.264 MP4 video only; no model score was produced."
        )
    if manifest.get("size", 0) > PREVIEW_LIMIT:
        return False, unavailable("The ML preview limit is 32 MiB; no model score was produced.")

    # Importing service lazily avoids a module cycle and lets local demo mode run
    # without Redis or MinIO when the optional ML bridge is disabled.
    from . import service as s

    if not s.queue or not s.store:
        return False, unavailable(
            "ML inference is enabled but Redis and MinIO are not configured; no model score was produced."
        )

    payload = request_for(job, manifest)
    try:
        s.queue.xadd(JOBS_STREAM, {"payload": json.dumps(payload, allow_nan=False)})
    except Exception:
        return False, unavailable(
            "The ML queue could not accept this job; no model score was produced."
        )
    return True, {
        "source": "ml_preview",
        "is_mock": False,
        "inference_status": "queued",
        "description": "Queued for the experimental video model. The score is uncalibrated.",
        "video_fake_score": None,
        "audio_fake_score": None,
        "prediction": None,
    }


def _normalize(envelope):
    if envelope.get("schema_version") != "1.0-preview":
        raise ValueError("unsupported inference schema")
    if not isinstance(envelope.get("job_id"), str) or envelope.get("media_id") != envelope["job_id"]:
        raise ValueError("invalid inference correlation ids")
    result = envelope.get("result")
    if not isinstance(result, dict):
        raise ValueError("missing inference result")
    if result.get("status") == "completed":
        score = result.get("video_fake_score")
        if (
            result.get("is_mock") is not False
            or result.get("assessment") != "experimental_video_score"
            or result.get("model_version") != "efficientnet-b0-320-v1-preview"
            or not isinstance(score, (int, float))
            or not 0 <= score <= 1
            or result.get("combined_fake_score") != score
            or result.get("audio_fake_score") is not None
            or result.get("audio_status") not in ("no_track", "present_unanalyzed")
        ):
            raise ValueError("invalid completed inference result")
        audio = (
            "No audio track was found."
            if result["audio_status"] == "no_track"
            else "An audio track is present, but audio analysis is not available in this preview."
        )
        return envelope["job_id"], "complete", {
            "source": "ml_preview",
            "is_mock": False,
            "inference_status": "complete",
            "assessment": "experimental_video_score",
            "model_version": result["model_version"],
            "video_fake_score": float(score),
            "audio_fake_score": None,
            "audio_status": result["audio_status"],
            "prediction": None,
            "description": f"Experimental video score: {float(score):.1%} (uncalibrated). {audio}",
        }
    if result.get("status") == "failed":
        code = result.get("error", {}).get("code", "preview_unavailable")
        if code not in {
            "upload_timeout", "video_too_large", "unsupported_media_type", "video_unreadable",
            "worker_busy", "media_unavailable", "preview_unavailable",
        }:
            raise ValueError("invalid inference error")
        return envelope["job_id"], "inference_unavailable", unavailable(
            f"The ML preview could not analyze this video ({code}); no model score was produced."
        ) | {"error_code": code, "inference_status": "failed"}
    raise ValueError("invalid inference status")


def consume_results(block_ms=25):
    """Persist ML results. The catalog remains the source of truth for job state."""
    from redis.exceptions import ResponseError

    from . import service as s

    if not s.queue:
        return 0
    try:
        s.queue.xgroup_create(RESULTS_STREAM, RESULT_GROUP, id="0-0", mkstream=True)
    except ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise
    global RESULT_CURSOR
    claimed = s.queue.xautoclaim(
        RESULTS_STREAM, RESULT_GROUP, CONSUMER, 300_000,
        start_id=RESULT_CURSOR, count=10,
    )
    RESULT_CURSOR, messages = claimed[:2]
    entries = [(RESULTS_STREAM, messages)] if messages else s.queue.xreadgroup(
        RESULT_GROUP, CONSUMER, {RESULTS_STREAM: ">"}, count=10, block=block_ms
    )
    handled = 0
    for _, messages in entries:
        for message_id, fields in messages:
            try:
                envelope = json.loads(fields[b"payload"])
                job, status, result = _normalize(envelope)
                with s.engine.begin() as db:
                    row = db.execute(select(s.jobs).where(s.jobs.c.id == job)).mappings().first()
                    if row and row["status"] == "inference_queued":
                        previous = json.loads(row["result"] or "{}")
                        result.update({k: previous[k] for k in ("frames", "frame_status") if k in previous})
                        changed = db.execute(
                            update(s.jobs).where(
                                s.jobs.c.id == job, s.jobs.c.status == "inference_queued"
                            ).values(status=status, result=json.dumps(result, allow_nan=False))
                        )
                        if changed.rowcount:
                            s.audit(db, status, job)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                # Invalid result messages are acknowledged to avoid poisoning the group.
                pass
            s.queue.xack(RESULTS_STREAM, RESULT_GROUP, message_id)
            handled += 1
    return handled
