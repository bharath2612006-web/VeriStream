"""Bounded video decoding in a separate process. Only the video stream is mapped."""

import hashlib
import subprocess
import tempfile
from pathlib import Path

from . import provenance as p

MAX_FRAMES = 301


def decode(path: Path):
    # Deny network and nested input protocols. Use a fixed demuxer and pixel format.
    with path.open("rb") as source:
        head = source.read(16)
    fmt = "mov" if head[4:8] == b"ftyp" else "matroska"
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-max_alloc",
        "67108864",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        fmt,
        "-f",
        fmt,
        "-threads",
        "1",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-frames:v",
        str(MAX_FRAMES),
        "-vf",
        "scale=160:90:flags=bilinear,format=rgb24",
        "-threads",
        "1",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with tempfile.TemporaryFile() as output:
        subprocess.run(
            command, stdout=output, stderr=subprocess.DEVNULL, timeout=20, check=True
        )
        output.seek(0)
        leaves = []
        while True:
            rgb = output.read(160 * 90 * 3)
            if not rgb:
                break
            if len(rgb) != 160 * 90 * 3:
                raise ValueError("Incomplete decoded frame")
            leaves.append(hashlib.sha256(b"\x00" + rgb).hexdigest())
    if not leaves:
        raise ValueError("No decodable frames")
    return leaves


def preview_frame(path: Path, index: int):
    """Decode one of the first MAX_FRAMES frames as a bounded JPEG preview."""
    if not 0 <= index < MAX_FRAMES:
        raise ValueError("Frame is outside the preview limit")
    with path.open("rb") as source:
        head = source.read(16)
    fmt = "mov" if head[4:8] == b"ftyp" else "matroska"
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-max_alloc", "67108864",
        "-protocol_whitelist", "file", "-format_whitelist", fmt,
        "-f", fmt, "-threads", "1", "-i", str(path),
        "-map", "0:v:0", "-an", "-sn", "-dn",
        "-vf", f"select=eq(n\\,{index}),scale=960:540:force_original_aspect_ratio=decrease:flags=bilinear,pad=960:540:(ow-iw)/2:(oh-ih)/2,format=yuvj420p",
        "-frames:v", "1", "-threads", "1", "-f", "image2pipe",
        "-vcodec", "mjpeg", "pipe:1",
    ]
    result = subprocess.run(
        command, capture_output=True, timeout=20, check=True
    )
    if not result.stdout.startswith(b"\xff\xd8") or len(result.stdout) > 4 * 1024 * 1024:
        raise ValueError("Could not create a safe frame preview")
    return result.stdout


def frame_record(job, manifest, source, key):
    leaves = decode(source)
    metadata = {
        "version": 1,
        "job": job,
        "source_sha256": manifest["sha256"],
        "encoding": "rgb24/160x90/bilinear",
        "coverage": "first 301 decoded frames",
        "leaf_count": len(leaves),
        "merkle_root": p.levels(leaves)[-1][0],
    }
    return {"certificate": p.certificate(key, metadata), "leaves": leaves}
