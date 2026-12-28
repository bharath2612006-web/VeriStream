"""VeriStream transparency log service."""

import base64
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .log import Log, Rejected

STATE = Path(os.getenv("STATE_DIR", "data"))
WEB = Path(os.getenv("WEB_DIR", Path(__file__).resolve().parents[2] / "frontend" / "dist"))

app = FastAPI(title="VeriStream transparency log", version="2.0.0")
log = Log(STATE)

# A fresh log starts with the demo credentials the web app ships (real signatures from the browser
# pipeline), so the sample copies have something to match. Disable with SEED_DEMO=false.
if not log.leaves and os.getenv("SEED_DEMO", "true") != "false" and (WEB / "seed.json").is_file():
    for record in json.loads((WEB / "seed.json").read_text()):
        log.append(record["manifest"], record["entry"]["signature"], record["features"])


class Submission(BaseModel):
    manifest: dict
    signature: str = Field(max_length=200)
    features: dict


class Search(BaseModel):
    embedding: str = Field(max_length=4000)
    phash: str = Field(pattern=r"^[0-9a-f]{16}$")
    k: int = Field(5, ge=1, le=50)


def bad(exc: Exception):
    raise HTTPException(status_code=400, detail=str(exc))


# Same relay as worker/index.js: NASA's CDN often omits the cross-origin header the browser needs to
# read pixels. One host only, no redirects, so this cannot be used as an open proxy.
MEDIA_URL = re.compile(r"https://images-assets\.nasa\.gov/image/[^?#\s]+\.(?:jpe?g|png)", re.I)
MEDIA_MAX = 25 * 1024 * 1024


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


media_opener = urllib.request.build_opener(NoRedirect)


@app.get("/media")
def media(url: str = Query(max_length=500)):
    if not MEDIA_URL.fullmatch(url):
        raise HTTPException(403, "This source is not allowed")
    try:
        with media_opener.open(url, timeout=20) as res:
            kind = res.headers.get_content_type()
            body = res.read(MEDIA_MAX + 1)
    except (urllib.error.URLError, TimeoutError):
        raise HTTPException(502, "The source did not return an image")
    if kind not in ("image/jpeg", "image/png"):
        raise HTTPException(502, "The source did not return an image")
    if len(body) > MEDIA_MAX:
        raise HTTPException(413, "Image too large")
    return Response(body, media_type=kind, headers={"cache-control": "public, max-age=86400", "x-content-type-options": "nosniff"})


@app.get("/api/v1/health")
def health():
    return {"service": "veristream", "entries": len(log.leaves), "log_key": log.public}


@app.post("/api/v1/entries", status_code=201)
def submit(s: Submission):
    try:
        return log.append(s.manifest, s.signature, s.features)
    except Rejected as exc:
        bad(exc)


@app.get("/api/v1/entries")
def entries(offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200)):
    return log.page(offset, limit)


@app.get("/api/v1/entries/by-sha256/{digest}")
def by_sha(digest: str):
    return {"record": log.by_sha256(digest.lower())}


@app.get("/api/v1/entries/{idx}")
def entry(idx: int):
    record = log.get(idx)
    if not record:
        raise HTTPException(404, "no such entry")
    return record


@app.post("/api/v1/search")
def search(q: Search):
    try:
        raw = base64.b64decode(q.embedding, validate=True)
    except ValueError:
        bad(ValueError("embedding is not base64"))
    if len(raw) != 1280:
        bad(ValueError("embedding must be 1280 int8 values"))
    return log.search(raw, q.phash, q.k)


@app.get("/api/v1/log/sth")
def sth():
    return log.sth()


@app.get("/api/v1/log/proof/inclusion")
def inclusion(index: int, tree_size: int):
    try:
        return {"proof": log.inclusion(index, tree_size)}
    except Rejected as exc:
        bad(exc)


@app.get("/api/v1/log/proof/consistency")
def consistency(first: int, second: int):
    try:
        return {"proof": log.consistency(first, second)}
    except Rejected as exc:
        bad(exc)


if WEB.is_dir():
    app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        target = (WEB / path).resolve()
        if path and target.is_file() and WEB.resolve() in target.parents:
            return FileResponse(target)
        return FileResponse(WEB / "index.html")
