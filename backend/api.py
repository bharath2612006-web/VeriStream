import base64
import json
import os
import secrets
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager
import asyncio

from fastapi import (
    BackgroundTasks,
    Cookie,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Histogram, generate_latest
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, insert, select

from . import service as s
from . import provenance as p


@asynccontextmanager
async def lifespan(app):
    if not s.queue:
        with s.engine.connect() as db:
            pending = db.scalars(
                select(s.jobs.c.id).where(s.jobs.c.status == "queued")
            ).all()
        for job in pending:
            await asyncio.to_thread(s.process, job)
    yield


app = FastAPI(title="VeriStream", version="0.1.0", lifespan=lifespan)
api = "/api/v1"
latency = Histogram(
    "veristream_http_seconds", "HTTP request latency", ["route", "method"]
)
LIMIT = 64 * 1024 * 1024


@app.middleware("http")
async def measure(request: Request, next_call):
    if request.method in {"POST", "PUT"}:
        length = request.headers.get("content-length")
        if length is None or not length.isdecimal():
            return Response("Content-Length required", status_code=411)
        if int(length) > LIMIT + 1024 * 1024:
            return Response("Request too large", status_code=413)
    start = time.monotonic()
    response = await next_call(request)
    route = request.scope.get("route")
    latency.labels(getattr(route, "path", "unmatched"), request.method).observe(
        time.monotonic() - start
    )
    response.headers["Cache-Control"] = "no-store"
    return response


class Login(BaseModel):
    password: str = Field(max_length=1024)


from contextvars import ContextVar

workspace = ContextVar("workspace", default="local")


def owned():
    if s.MODE == "demo":
        return True
    return s.jobs.c.id.in_(select(s.ownership.c.job).where(s.ownership.c.owner == workspace.get()))


def upload_root():
    if s.MODE == "demo":
        return s.ROOT
    root = s.ROOT / "workspaces" / workspace.get()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    return root


async def member(vs_session: str = Cookie(default="")):
    if s.MODE == "demo" and os.getenv("LOCAL_NO_AUTH") == "true":
        return "analyst"
    with s.engine.connect() as db:
        expires = db.scalar(
            select(s.sessions.c.expires).where(
                s.sessions.c.token == s.token_hash(vs_session)
            )
        )
    if not expires or expires < time.time():
        raise HTTPException(401, "Analyst login required")

    if s.MODE == "production":
        parts = vs_session.split(".")
        if len(parts) != 3 or parts[0] != "u":
            raise HTTPException(401, "Sign in again")
        workspace.set(parts[1])
    return "reviewer" if vs_session.startswith("r.") else "analyst"


def analyst(role: str = Depends(member)):
    if role != "analyst":
        raise HTTPException(403, "Analysis requires an analyst account")


@app.post(api + "/workspaces")
def create_workspace():
    if s.MODE != "production":
        raise HTTPException(404, "Local workspace")
    key = secrets.token_urlsafe(32)
    with s.engine.begin() as db:
        db.execute(insert(s.accounts).values(owner=s.token_hash(key)))
    return {"key": key}


@app.post(api + "/login")
def login(payload: Login, response: Response):
    reviewer = os.getenv("REVIEWER_PASSWORD", "")
    if s.MODE == "production":
        owner = s.token_hash(payload.password)
        with s.engine.connect() as db:
            if not db.scalar(select(s.accounts.c.owner).where(s.accounts.c.owner == owner)):
                raise HTTPException(401, "Invalid workspace key")
        role = "analyst"
    elif secrets.compare_digest(payload.password.encode(), s.PASSWORD.encode()):
        role = "analyst"
    elif len(reviewer) >= 12 and secrets.compare_digest(
        payload.password.encode(), reviewer.encode()
    ):
        role = "reviewer"
    else:
        raise HTTPException(401, "Invalid credentials")
    token = ("r." if role == "reviewer" else "a.") + secrets.token_urlsafe(32)
    if s.MODE == "production":
        token = "u." + owner + "." + secrets.token_urlsafe(32)
    with s.engine.begin() as db:
        db.execute(delete(s.sessions).where(s.sessions.c.expires <= time.time()))
        db.execute(
            insert(s.sessions).values(
                token=s.token_hash(token), expires=time.time() + 28800
            )
        )
        s.audit(db, "login")
    response.set_cookie(
        "vs_session",
        token,
        httponly=True,
        secure=s.MODE == "production",
        samesite="strict",
        max_age=28800,
    )
    return {"role": role}


@app.post(api + "/logout")
def logout(response: Response, vs_session: str = Cookie(default="")):
    with s.engine.begin() as db:
        db.execute(
            delete(s.sessions).where(s.sessions.c.token == s.token_hash(vs_session))
        )
    response.delete_cookie("vs_session")
    return {"ok": True}


@app.get(api + "/session")
def session(role: str = Depends(member)):
    return {"role": role, "mode": s.MODE, "local_access": os.getenv("LOCAL_NO_AUTH") == "true"}


@app.get(api + "/health")
def health():
    with s.engine.connect() as db:
        db.execute(select(1))
    return {"status": "online", "mode": s.MODE}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def media_type(head):
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "audio/wav"
    if head[4:8] == b"ftyp":
        return "video/mp4"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"
    raise HTTPException(415, "Expected a WAV, MP4 or WebM container")


@app.post(api + "/jobs", status_code=202, dependencies=[Depends(analyst)])
def submit(background: BackgroundTasks, media: UploadFile = File(...)):
    if not media.size or media.size > LIMIT:
        raise HTTPException(413, "Upload must be between 1 byte and 64 MiB")
    kind = media_type(media.file.read(16))
    media.file.seek(0)
    sha, leaves, size = p.inspect_stream(media.file)
    job, created = secrets.token_hex(16), time.time()
    manifest = {
        "version": 1,
        "job": job,
        "issued_at": int(created),
        "sha256": sha,
        "size": size,
        "media_type": kind,
        "block_size": p.BLOCK,
        "leaf_count": len(leaves),
        "merkle_root": p.levels(leaves)[-1][0],
    }
    cert = p.certificate(s.key, manifest)
    media.file.seek(0)
    with s.engine.begin() as db:
        if s.MODE == "production":
            owner = workspace.get()
            db.execute(select(s.accounts).where(s.accounts.c.owner == owner).with_for_update())
            if db.scalar(select(func.count()).select_from(s.ownership).where(s.ownership.c.owner == owner)) >= 10:
                raise HTTPException(429, "Remove an upload before adding another (10 maximum)")
            db.execute(insert(s.ownership).values(job=job, owner=owner))
        s.save_media(job, media.file, size)
        db.execute(
            insert(s.jobs).values(
                id=job,
                name=Path(media.filename or "media").name[:255],
                created=created,
                status="queued",
                certificate=json.dumps(cert),
                leaves=json.dumps(leaves),
            )
        )
        s.audit(db, "media_ingested", job)
    if not s.queue:
        background.add_task(s.process, job)
    return {"id": job, "status": "queued"}


@app.get(api + "/jobs", dependencies=[Depends(member)])
def listings():
    with s.engine.connect() as db:
        rows = db.execute(
            select(s.jobs.c.id, s.jobs.c.name, s.jobs.c.status, s.jobs.c.created,
                   s.jobs.c.certificate)
            .where(owned())
            .order_by(s.jobs.c.created.desc())
            .limit(200)
        ).mappings()
        result = []
        for row in rows:
            item = dict(row)
            certificate = json.loads(item.pop("certificate") or "{}")
            item["media_type"] = certificate.get("manifest", {}).get("media_type")
            result.append(item)
        return result


def lookup(job):
    with s.engine.connect() as db:
        row = db.execute(select(s.jobs).where(s.jobs.c.id == job, owned())).mappings().first()
    if row is None:
        raise HTTPException(404, "Unknown job")
    return row


@app.get(api + "/jobs/{job}", dependencies=[Depends(member)])
def detail(job: str):
    row = lookup(job)
    return {
        "id": job,
        "name": row["name"],
        "status": row["status"],
        "certificate": json.loads(row["certificate"]),
        "result": json.loads(row["result"] or "null"),
    }


@app.delete(api + "/jobs/{job}", dependencies=[Depends(analyst)])
def remove(job: str):
    if s.MODE != "production":
        raise HTTPException(403, "Only private workspaces support deletion")
    lookup(job)
    s.remove_job(job)
    return {"removed": True}


@app.get(api + "/jobs/{job}/samples", dependencies=[Depends(member)])
def samples(job: str):
    manifest = json.loads(lookup(job)["certificate"])["manifest"]
    from .samples import inspect_video
    if not manifest.get("media_type", "").startswith("video/"):
        raise HTTPException(422, "Choose a video upload.")
    try:
        with tempfile.TemporaryDirectory(dir=s.ROOT) as folder:
            source = Path(folder) / "media"
            if s.store:
                s.store.fget_object(s.bucket, job, str(source))
            else:
                source = s.ROOT / job
            return inspect_video(source, Path(folder))
    except (OSError, ValueError, subprocess.SubprocessError):
        raise HTTPException(422, "Could not sample this clip. Try a short H.264 MP4 with at least four frames.")


@app.get(api + "/jobs/{job}/frames/{index}/image", dependencies=[Depends(member)])
def frame_image(job: str, index: int):
    row = lookup(job)
    result = json.loads(row["result"] or "{}")
    frames = result.get("frames")
    if not frames or not 0 <= index < len(frames["leaves"]):
        raise HTTPException(404, "No decoded preview for this frame")

    from .frames import preview_frame

    try:
        if s.store:
            with tempfile.TemporaryDirectory(dir=s.ROOT) as folder:
                source = Path(folder) / "media"
                s.store.fget_object(s.bucket, job, str(source))
                image = preview_frame(source, index)
        else:
            image = preview_frame(s.ROOT / job, index)
    except (OSError, ValueError, subprocess.SubprocessError):
        raise HTTPException(422, "Could not decode this frame from the uploaded video")
    return Response(
        image,
        media_type="image/jpeg",
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-store"},
    )


@app.get(api + "/jobs/{job}/proof/{index}", dependencies=[Depends(member)])
def inclusion(job: str, index: int):
    leaves = json.loads(lookup(job)["leaves"])
    if not 0 <= index < len(leaves):
        raise HTTPException(404, "Unknown byte block")
    return {"index": index, "hash": leaves[index], "path": p.proof(leaves, index)}


@app.get(api + "/jobs/{job}/media", dependencies=[Depends(member)])
def job_media(job: str, request: Request):
    row = lookup(job)
    manifest = json.loads(row["certificate"] or "{}").get("manifest", {})
    total = manifest.get("size", 0)
    if not total:
        raise HTTPException(404, "Original media is unavailable")

    start, end, status = 0, total - 1, 200
    raw_range = request.headers.get("range")
    if raw_range:
        try:
            unit, value = raw_range.split("=", 1)
            if unit != "bytes" or "," in value:
                raise ValueError
            first, last = value.split("-", 1)
            if first:
                start = int(first)
                end = int(last) if last else total - 1
            else:
                suffix = int(last)
                if suffix <= 0:
                    raise ValueError
                start, end = max(0, total - suffix), total - 1
            if start < 0 or start >= total or end < start:
                raise ValueError
            end = min(end, total - 1)
            status = 206
        except ValueError:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{total}"})

    length = end - start + 1

    def content():
        if s.store:
            remote = s.store.get_object(
                s.bucket, job, offset=start, length=length if status == 206 else 0
            )
            try:
                while True:
                    part = remote.read(64 * 1024)
                    if not part:
                        break
                    yield part
            finally:
                remote.close()
                remote.release_conn()
        else:
            with (s.ROOT / job).open("rb") as source:
                source.seek(start)
                remaining = length
                while remaining:
                    part = source.read(min(64 * 1024, remaining))
                    if not part:
                        break
                    remaining -= len(part)
                    yield part

    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(length),
        "Content-Disposition": "inline",
        "X-Content-Type-Options": "nosniff",
    }
    if status == 206:
        headers["Content-Range"] = f"bytes {start}-{end}/{total}"
    return StreamingResponse(
        content(), status_code=status,
        media_type=manifest.get("media_type", "application/octet-stream"),
        headers=headers,
    )


@app.get(api + "/keys")
def keys():
    return {
        kid: base64.b64encode(raw).decode() for kid, raw in s.trusted_keys().items()
    }


@app.post(api + "/verify")
def verify(certificate: str = Form(...), media: Optional[UploadFile] = File(None)):
    if len(certificate) > 16384 or (media and (media.size or 0) > LIMIT):
        raise HTTPException(413, "Verification input too large")
    try:
        cert = json.loads(certificate)
        valid = p.verify(cert, s.trusted_keys())
    except (ValueError, RecursionError):
        raise HTTPException(422, "Invalid certificate JSON")
    matches = None
    if media and valid:
        matches = bool(media.size) and p.inspect_stream(media.file)[0] == cert[
            "manifest"
        ].get("sha256", cert["manifest"].get("source_sha256"))
    return {"signature_valid": valid, "file_matches": matches}


@app.get(api + "/audit", dependencies=[Depends(member)])
def audit(offset: int = 0, search: str = ""):
    with s.engine.connect() as db:
        rows = db.execute(
            select(s.events)
            .where(s.events.c.job.in_(select(s.jobs.c.id).where(owned())) if s.MODE == "production" else True)
            .where(
                s.events.c.action.contains(search, autoescape=True)
                | s.events.c.job.contains(search, autoescape=True)
            )
            .order_by(s.events.c.id.desc())
            .offset(max(0, offset))
            .limit(30)
        ).mappings()
        return [dict(row) for row in rows]


@app.get(api + "/monitor", dependencies=[Depends(member)])
def monitor():
    with s.engine.connect() as db:
        counts = dict(
            db.execute(
                select(s.jobs.c.status, func.count()).where(owned()).group_by(s.jobs.c.status)
            ).all()
        )
    return {
        "mode": s.MODE,
        "jobs_by_status": counts,
        "storage": "Amazon S3" if s.MODE == "production" else "MinIO" if s.store else "Local disk",
        "worker": (
            (
                "Redis · online"
                if s.queue.exists("vs:worker:heartbeat")
                else "Redis · offline"
            )
            if s.queue
            else "In process"
        ),
    }


from . import uploads
from tempfile import TemporaryFile


class UploadPlan(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    size: int = Field(gt=0, le=uploads.MAX_SIZE)


@app.post(api + "/uploads", dependencies=[Depends(analyst)])
def begin_upload(plan: UploadPlan):
    return uploads.begin(upload_root(), plan.name, plan.size)


@app.put(api + "/uploads/{upload_id}/{index}", dependencies=[Depends(analyst)])
def write_part(upload_id: str, index: int, part: UploadFile = File(...)):
    return uploads.part(uploads.locate(upload_root(), upload_id), index, part.file, part.size)


@app.post(api + "/uploads/{upload_id}/finish", dependencies=[Depends(analyst)])
def finish_upload(upload_id: str, background: BackgroundTasks):
    import shutil

    folder = uploads.locate(upload_root(), upload_id)
    with uploads.lock(folder / ".lock"):
        done = folder / "done"
        if done.exists():
            return json.loads(done.read_text())
        meta = json.loads((folder / "meta.json").read_text())
        with TemporaryFile(dir=s.ROOT) as combined:
            paths = [
                folder / str(i)
                for i in range((meta["size"] + uploads.CHUNK - 1) // uploads.CHUNK)
            ]
            for part_path in paths:
                if not part_path.exists():
                    raise HTTPException(409, "Upload incomplete")
                with part_path.open("rb") as chunk:
                    shutil.copyfileobj(chunk, combined)
            combined.seek(0)
            job = submit(
                background,
                UploadFile(combined, filename=meta["name"], size=meta["size"]),
            )
            done.write_text(json.dumps(job))
            for part_path in paths:
                part_path.unlink()
            return job


@app.get(api + "/jobs/{job}/frames/{index}", dependencies=[Depends(member)])
def frame_proof(job: str, index: int):
    result = json.loads(lookup(job)["result"] or "{}")
    frames = result.get("frames")
    if not frames or not 0 <= index < len(frames["leaves"]):
        raise HTTPException(404, "No proof for this frame")
    leaves = frames["leaves"]
    return {
        "hash": leaves[index],
        "path": p.proof(leaves, index),
        "certificate": frames["certificate"],
    }


@app.get(api + "/dashboard", dependencies=[Depends(member)])
def dashboard():
    with s.engine.connect() as db:
        statuses = dict(
            db.execute(
                select(s.jobs.c.status, func.count()).where(owned()).group_by(s.jobs.c.status)
            ).all()
        )
        signed = db.scalar(
            select(func.count())
            .select_from(s.jobs)
            .where(owned(), s.jobs.c.certificate.is_not(None))
        )
    return {
        "total": sum(statuses.values()),
        "signed": signed,
        "queued": statuses.get("queued", 0),
        "inconclusive": statuses.get("complete", 0),
        "unavailable": statuses.get("inference_unavailable", 0),
    }
