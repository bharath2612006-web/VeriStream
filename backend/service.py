import base64
import hashlib
import subprocess
import tempfile
import json
import os
import time
from pathlib import Path

from sqlalchemy import (
    Column,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    insert,
    select,
    update,
)
from minio import Minio
from minio.credentials import IamAwsProvider
from redis import Redis

from . import provenance as p

ROOT = Path(os.getenv("STATE_DIR", "data"))
ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
MODE = os.getenv("APP_MODE", "demo")
if MODE == "production" and os.getenv("LOCAL_NO_AUTH", "false").lower() != "false":
    raise RuntimeError("Production requires authentication")
if MODE not in {"demo", "production"}:
    raise RuntimeError("Unknown APP_MODE")
PASSWORD = os.getenv("ANALYST_PASSWORD", "")
if MODE == "demo" and len(PASSWORD) < 12:
    raise RuntimeError("Set an analyst password of at least 12 characters")
if MODE == "production" and not os.getenv("SIGNING_KEY_FILE"):
    raise RuntimeError("Production requires SIGNING_KEY_FILE")
if MODE == "production" and not all(os.getenv(k) for k in (
    "DATABASE_URL", "REDIS_URL", "VERISTREAM_BUCKET", "AWS_REGION", "S3_ENDPOINT"
)):
    raise RuntimeError("Production requires a database, worker queue and private S3 bucket")
engine = create_engine(
    os.getenv("DATABASE_URL", "sqlite:///" + str(ROOT / "catalog.db"))
)
meta = MetaData()
jobs = Table(
    "jobs",
    meta,
    Column("id", String(32), primary_key=True),
    Column("name", Text),
    Column("created", Float),
    Column("status", String(32)),
    Column("certificate", Text),
    Column("leaves", Text),
    Column("result", Text),
)
sessions = Table(
    "sessions",
    meta,
    Column("token", String(64), primary_key=True),
    Column("expires", Float),
)
events = Table(
    "events",
    meta,
    Column("id", Integer, primary_key=True),
    Column("created", Float),
    Column("action", Text),
    Column("job", String(32)),
)
versions = Table(
    "schema_migrations",
    meta,
    Column("version", Integer, primary_key=True),
    Column("applied", Float),
)


accounts = Table("accounts", meta, Column("owner", String(64), primary_key=True))
ownership = Table("ownership", meta, Column("job", String(32), primary_key=True),
                  Column("owner", String(64), nullable=False, index=True))


def migrate():
    """Upgrade a new or legacy initial catalog without discarding existing rows."""
    with engine.begin() as db:
        if engine.dialect.name == "postgresql":
            from sqlalchemy import text

            db.execute(text("SELECT pg_advisory_xact_lock(6249123)"))
        elif engine.dialect.name == "sqlite":
            db.exec_driver_sql("BEGIN IMMEDIATE")
        versions.create(db, checkfirst=True)
        accounts.create(db, checkfirst=True)
        ownership.create(db, checkfirst=True)
        current = db.scalar(
            select(versions.c.version).order_by(versions.c.version.desc()).limit(1)
        )
        if current and current > 1:
            raise RuntimeError("Database requires a newer platform version")
        if not current:
            meta.create_all(db)
            db.execute(insert(versions).values(version=1, applied=time.time()))


migrate()
key = p.keypair(ROOT)
queue = Redis.from_url(os.environ["REDIS_URL"]) if os.getenv("REDIS_URL") else None
bucket = os.getenv("VERISTREAM_BUCKET", "veristream-media")
store = (
    Minio(os.environ["S3_ENDPOINT"], credentials=IamAwsProvider(), secure=True,
          region=os.environ["AWS_REGION"])
    if MODE == "production" else
    Minio(
        os.environ["S3_ENDPOINT"],
        access_key=os.environ["S3_ACCESS_KEY"],
        secret_key=os.environ["S3_SECRET_KEY"],
        secure=os.getenv("S3_TLS", "true") == "true",
    )
    if os.getenv("S3_ENDPOINT")
    else None
)


def audit(db, action, job=""):
    db.execute(insert(events).values(created=time.time(), action=action, job=job))


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def trusted_keys():
    public = p.public_bytes(key)
    keys = {p.digest(public): public}
    if os.getenv("TRUST_REGISTRY"):
        registry = json.loads(Path(os.environ["TRUST_REGISTRY"]).read_text())
        for encoded in registry["trusted"]:
            raw = base64.b64decode(encoded, validate=True)
            keys[p.digest(raw)] = raw
        for revoked in registry["revoked"]:
            keys.pop(revoked, None)
    return keys


def save_media(job, stream, size):
    if store:
        if MODE == "demo" and not store.bucket_exists(bucket):
            from minio.error import S3Error

            try:
                store.make_bucket(bucket)
            except S3Error as exc:
                if exc.code != "BucketAlreadyOwnedByYou":
                    raise
        store.put_object(bucket, job, stream, size)
    else:
        import shutil

        with (ROOT / job).open("xb") as output:
            shutil.copyfileobj(stream, output)


def remove_job(job):
    from sqlalchemy import delete
    with engine.begin() as db:
        if store:
            store.remove_object(bucket, job)
        else:
            (ROOT / job).unlink(missing_ok=True)
        db.execute(delete(ownership).where(ownership.c.job == job))
        db.execute(delete(jobs).where(jobs.c.id == job))
        db.execute(delete(events).where(events.c.job == job))


def maintain():
    import shutil
    now = time.time()
    if MODE == "production":
        for folder in (ROOT / "workspaces").glob("*/incoming/*"):
            if folder.is_dir() and not folder.is_symlink() and folder.stat().st_mtime < now - 86400:
                shutil.rmtree(folder)
    with engine.begin() as db:
        stale = db.execute(select(jobs.c.id, jobs.c.result).where(
            jobs.c.status == "inference_queued", jobs.c.created < now - 900))
        for job, raw in stale.all():
            result = json.loads(raw or "{}")
            result.update(inference_status="failed", description="Scoring timed out. No score available.")
            db.execute(update(jobs).where(jobs.c.id == job, jobs.c.status == "inference_queued")
                       .values(status="inference_unavailable", result=json.dumps(result)))
        expired = db.scalars(select(ownership.c.job).join(jobs, ownership.c.job == jobs.c.id)
                             .where(jobs.c.created < now - 7 * 86400).limit(100)).all()
    for job in expired:
        remove_job(job)


def process(job):
    with engine.begin() as db:
        row = db.execute(select(jobs).where(jobs.c.id == job)).mappings().first()
        if not row or row["status"] != "queued":
            return
        if MODE == "demo":
            result = {
                "source": "demo",
                "finding": "Inconclusive",
                "description": "Mock worker completed. No forensic measurements were taken from this upload.",
            }
            status = "complete"
        else:
            result = {
                "source": "system",
                "description": "Awaiting an approved inference service integration.",
            }
            status = "inference_unavailable"
        manifest = json.loads(row["certificate"] or "{}").get("manifest", {})
        if manifest.get("media_type", "").startswith("video/"):
            from .frames import frame_record

            try:
                if store:
                    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
                        source = Path(temp) / "media"
                        store.fget_object(bucket, job, str(source))
                        result["frames"] = frame_record(job, manifest, source, key)
                else:
                    result["frames"] = frame_record(job, manifest, ROOT / job, key)
            except (OSError, ValueError, subprocess.SubprocessError):
                result["frame_status"] = (
                    "Frame decoding unavailable or media exceeds decoder limits"
                )
        if os.getenv("ML_QUEUE_ENABLED", "false").lower() == "true":
            from .ml_integration import enqueue

            queued, inference_result = enqueue(job, manifest)
            if queued:
                result = {**inference_result, **{
                    key: result[key] for key in ("frames", "frame_status") if key in result
                }}
                status = "inference_queued"
            elif inference_result:
                result = {**inference_result, **{
                    key: result[key] for key in ("frames", "frame_status") if key in result
                }}
                status = "inference_unavailable"
        changed = db.execute(
            update(jobs)
            .where(jobs.c.id == job, jobs.c.status == "queued")
            .values(status=status, result=json.dumps(result))
        )
        if changed.rowcount:
            audit(db, status, job)
