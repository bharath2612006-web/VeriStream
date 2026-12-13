"""Run the team's actual preview decoder without loading model weights."""
import base64
import io
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageStat
from ml_engine.preview_decode import SIZE, MAX_BYTES


def inspect_video(source, folder):
    def decode(path):
        return subprocess.run(
            [sys.executable, "-m", "ml_engine.preview_decode", str(path)],
            stdout=subprocess.PIPE, timeout=32, check=True,
        ).stdout

    proxy = source.stat().st_size > MAX_BYTES
    if not proxy:
        try:
            data = decode(source)
        except subprocess.CalledProcessError:
            proxy = True
    if proxy:
        preview = Path(folder) / "preview.mp4"
        subprocess.run([
            "ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "file",
            "-format_whitelist", "mov,matroska,webm", "-threads", "2", "-i", str(source),
            "-t", "60", "-vf", "fps=10,scale=480:480:force_original_aspect_ratio=decrease:force_divisible_by=2",
            "-an", "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", str(preview),
        ], timeout=35, check=True)
        data = decode(preview)
    stride = SIZE * SIZE * 3
    if len(data) != 1 + 4 * stride:
        raise ValueError("Incomplete samples")
    frames = []
    for start in range(1, len(data), stride):
        image = Image.frombytes("RGB", (SIZE, SIZE), data[start:start + stride])
        brightness = round(ImageStat.Stat(image.convert("L")).mean[0] / 255 * 100)
        output = io.BytesIO()
        image.save(output, "JPEG", quality=88)
        frames.append({"image": base64.b64encode(output.getvalue()).decode(), "brightness": brightness})
    return {"frames": frames, "proxy": proxy, "audio": None if proxy else bool(data[0])}
