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
DECODER = Path(__file__).with_name("preview_decode.py")


@asynccontextmanager
async def lifespan(app):
    checkpoint = Path(os.environ["VERISTREAM_CHECKPOINT"])
    with checkpoint.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != CHECKSUM:
            raise RuntimeError("Checkpoint differs from the evaluated v1 preview model")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = efficientnet_b0(weights=None, num_classes=2)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    app.state.model = model.to(device).eval()
    app.state.device = device
    app.state.busy = asyncio.Lock()
    yield


app = FastAPI(title="VeriStream video preview", version="1.0.0-preview",
              description="Local research preview. Choose Try it out and upload an H.264 MP4. "
                          "The experimental score is uncalibrated. The checkpoint flagged "
                          "9 of 10 authentic clips in the local test at threshold 0.5.",
              lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])


def failure(code, status):
    return JSONResponse(dict(status="failed", error={"code": code}, prediction=None,
                             video_fake_score=None, combined_fake_score=None,
                             audio_fake_score=None), status_code=status)


def analyze(path, model, device):
    try:
        result = subprocess.run([sys.executable, str(DECODER), str(path)], capture_output=True,
                                timeout=30, check=True)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return failure("video_unreadable", 422)
    raw = result.stdout
    if len(raw) != 1 + 4 * SIZE * SIZE * 3:
        return failure("video_unreadable", 422)
    pixels = torch.frombuffer(bytearray(raw[1:]), dtype=torch.uint8).reshape(4, SIZE, SIZE, 3)
    with torch.inference_mode():
        logits = model(model_input(pixels.permute(0, 3, 1, 2).contiguous(), device))
        score = logits.mean(0).softmax(0)[1].item()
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
            return await asyncio.to_thread(analyze, path, app.state.model, app.state.device)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("VERISTREAM_PORT", "8765")))
