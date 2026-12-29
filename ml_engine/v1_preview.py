"""Loopback-only research preview. Run with VERISTREAM_CHECKPOINT set."""

import asyncio
import hashlib
import os
import subprocess
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from torchvision.models import efficientnet_b0

from preview_decode import MAX_BYTES, SIZE
from video_baseline import model_input

VERSION = "efficientnet-b0-320-v1-preview"
CHECKSUM = "2bbaa8379bc4982a62ad98984bfca309f5a072294b4c2e1241365f9968f757bf"
PHASE1_SHA = "04fc67fa8374d54ba832bf9ef83ae8935862a2d2e1c9278128285699b2803539"


PHASE39_SHA = "268fcb593fbcd6112d334566425df8fd03204d30f1d70cb051da24b84b4ad91b"
PHASE39_PARENT = "c2a799ce989dfa5661473c78af3b8eb88d32c60b4d1d324113164f34c1d0b5aa"
PHASE39 = "phase39-epoch3"
PHASE22_SHA = "e69a71a904beabbed86dbc4775f4c8c08b2ec6aec9546a0e3574c4a18018da15"
YUNET_SHA = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
PHASE22 = "phase22-epoch3"
ASSETS = Path(__file__).resolve().parents[1] / "artifacts" / "ffpp"


def checkpoint_label(digest):
    if digest == PHASE39_SHA:
        return PHASE39
    if digest == PHASE22_SHA:
        return PHASE22
    if digest == CHECKSUM:
        return "local-pilot"
    if digest == PHASE1_SHA:
        return "phase1-epoch6"
    raise RuntimeError("Unknown preview checkpoint checksum")


DECODER = Path(__file__).with_name("preview_decode.py")


@asynccontextmanager
async def lifespan(app):
    checkpoint = Path(os.getenv("VERISTREAM_CHECKPOINT", ASSETS / "phase39-selected.pt"))
    with checkpoint.open("rb") as f:
        app.state.revision = checkpoint_label(hashlib.file_digest(f, "sha256").hexdigest())
        f.seek(0)
        state = torch.load(f, map_location="cpu", weights_only=True)
    app.state.detector = None
    if app.state.revision in (PHASE22, PHASE39):
        expected = dict(epoch=3, frames=8, image_size=SIZE, threshold=0.48, face_crop=True)
        if app.state.revision == PHASE39:
            expected["source"] = PHASE39_PARENT
        if any(state.get(k) != v for k, v in expected.items()):
            raise RuntimeError(f"Unexpected {app.state.revision} metadata")
        detector = Path(os.getenv("VERISTREAM_YUNET", ASSETS / "yunet.onnx")).resolve()
        if hashlib.sha256(detector.read_bytes()).hexdigest() != YUNET_SHA:
            raise RuntimeError("Unexpected YuNet weights")
        app.state.detector = detector
    weights = state.pop("model")
    del state
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = efficientnet_b0(weights=None, num_classes=2)
    model.load_state_dict(weights)
    del weights
    app.state.model = model.to(device).eval()
    app.state.device = device
    app.state.busy = asyncio.Lock()
    yield


app = FastAPI(title="VeriStream video preview", version="1.0.0-preview",
              description="Local H.264 MP4 preview. Scores are experimental and uncalibrated.",
              lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])


def failure(code, status):
    return JSONResponse(dict(status="failed", error={"code": code}, prediction=None,
                             video_fake_score=None, combined_fake_score=None,
                             audio_fake_score=None), status_code=status)


def analyze(path, model, device, detector=None):
    samples = 8 if detector else 4
    args = [sys.executable, str(DECODER), str(path)]
    if detector:
        args.append(str(detector))
    try:
        result = subprocess.run(args, capture_output=True,
                                timeout=30, check=True)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return failure("video_unreadable", 422)
    raw = result.stdout
    if len(raw) != 1 + samples * SIZE * SIZE * 3:
        return failure("video_unreadable", 422)
    pixels = torch.frombuffer(bytearray(raw[1:]), dtype=torch.uint8).reshape(samples, SIZE, SIZE, 3)
    with torch.inference_mode():
        x = pixels.permute(0, 3, 1, 2)
        with torch.autocast("cuda", dtype=torch.float16, enabled=bool(detector) and device.type == "cuda"):
            logits = model(model_input(x if detector else x.contiguous(), device))
        if not torch.isfinite(logits).all():
            return failure("video_unreadable", 422)
        score = logits.float().mean(0).softmax(0)[1].item()
    return dict(status="completed", model_version=VERSION, is_mock=False,
                assessment="experimental_video_score", prediction=None, video_fake_score=score,
                combined_fake_score=score, audio_fake_score=None,
                audio_status="present_unanalyzed" if raw[0] else "no_track")


@app.post("/analyze", openapi_extra={"requestBody": {"required": True, "content": {
    "application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}}})
async def analyze_upload(request: Request):
    """Score a single H.264 MP4 (up to 32 MiB, 1080p and 1,800 frames)."""
    if request.headers.get("content-type", "").split(";")[0] not in ("application/octet-stream", "video/mp4"):
        return failure("unsupported_media_type", 415)
    if app.state.busy.locked():
        return failure("worker_busy", 429)
    async with app.state.busy:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.mp4"
            total = 0
            try:
                async with asyncio.timeout(30):
                    with path.open("wb") as f:
                        async for chunk in request.stream():
                            total += len(chunk)
                            if total > MAX_BYTES:
                                return failure("video_too_large", 413)
                            f.write(chunk)
            except TimeoutError:
                return failure("upload_timeout", 408)
            result = await asyncio.to_thread(analyze, path, app.state.model, app.state.device, app.state.detector)
            if isinstance(result, JSONResponse):
                return result
            return JSONResponse(result, headers={"X-VeriStream-Checkpoint": app.state.revision})


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("VERISTREAM_PORT", "8766")))
