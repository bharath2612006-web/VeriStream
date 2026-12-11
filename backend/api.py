import base64
import json
import os
import secrets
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


def member(vs_session: str = Cookie(default="")):
    with s.engine.connect() as db:
        expires = db.scalar(
            select(s.sessions.c.expires).where(
                s.sessions.c.token == s.token_hash(vs_session)
            )
        )
    if not expires or expires < time.time():
        raise HTTPException(401, "Analyst login required")

    return "reviewer" if vs_session.startswith("r.") else "analyst"


def analyst(role: str = Depends(member)):
    if role != "analyst":
        raise HTTPException(403, "Analysis requires an analyst account")


@app.post(api + "/login")
def login(payload: Login, response: Response):
    reviewer = os.getenv("REVIEWER_PASSWORD", "")
    if secrets.compare_digest(payload.password.encode(), s.PASSWORD.encode()):
        role = "analyst"
    elif len(reviewer) >= 12 and secrets.compare_digest(
        payload.password.encode(), reviewer.encode()
    ):
        role = "reviewer"
    else:
        raise HTTPException(401, "Invalid credentials")
    token = ("r." if role == "reviewer" else "a.") + secrets.token_urlsafe(32)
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
    return {"role": role, "mode": s.MODE}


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
    s.save_media(job, media.file, size)
    with s.engine.begin() as db:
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
            select(s.jobs.c.id, s.jobs.c.name, s.jobs.c.status, s.jobs.c.created)
            .order_by(s.jobs.c.created.desc())
            .limit(200)
        ).mappings()
        return [dict(row) for row in rows]


def lookup(job):
    with s.engine.connect() as db:
        row = db.execute(select(s.jobs).where(s.jobs.c.id == job)).mappings().first()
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


@app.get(api + "/jobs/{job}/proof/{index}", dependencies=[Depends(member)])
def inclusion(job: str, index: int):
    leaves = json.loads(lookup(job)["leaves"])
    if not 0 <= index < len(leaves):
        raise HTTPException(404, "Unknown byte block")
    return {"index": index, "hash": leaves[index], "path": p.proof(leaves, index)}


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
                select(s.jobs.c.status, func.count()).group_by(s.jobs.c.status)
            ).all()
        )
    return {
        "mode": s.MODE,
        "jobs_by_status": counts,
        "storage": "MinIO" if s.store else "Local disk",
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
    return uploads.begin(s.ROOT, plan.name, plan.size)


@app.put(api + "/uploads/{upload_id}/{index}", dependencies=[Depends(analyst)])
def write_part(upload_id: str, index: int, part: UploadFile = File(...)):
    return uploads.part(uploads.locate(s.ROOT, upload_id), index, part.file, part.size)


@app.post(api + "/uploads/{upload_id}/finish", dependencies=[Depends(analyst)])
def finish_upload(upload_id: str, background: BackgroundTasks):
    import shutil

    folder = uploads.locate(s.ROOT, upload_id)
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
                select(s.jobs.c.status, func.count()).group_by(s.jobs.c.status)
            ).all()
        )
        signed = db.scalar(
            select(func.count())
            .select_from(s.jobs)
            .where(s.jobs.c.certificate.is_not(None))
        )
    return {
        "total": sum(statuses.values()),
        "signed": signed,
        "queued": statuses.get("queued", 0),
        "inconclusive": statuses.get("complete", 0),
        "unavailable": statuses.get("inference_unavailable", 0),
    }
