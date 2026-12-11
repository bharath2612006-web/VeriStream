"""Decode a bounded MP4 in a short-lived process and return four RGB frames."""

import sys

import av

SIZE = 320
MAX_BYTES = 32 * 1024 * 1024


def decode(path):
    with open(path, "rb") as handle:
        if handle.read(12)[4:8] != b"ftyp":
            raise ValueError("Expected an MP4 file")
        handle.seek(0)
        with av.open(handle, format="mov", options={"enable_drefs": "0", "use_absolute_path": "0",
                                                    "protocol_whitelist": "pipe"}) as container:
            streams = container.streams.video
            if len(streams) != 1:
                raise ValueError("Expected one video stream")
            stream = streams[0]
            ctx = stream.codec_context
            if ctx.name != "h264" or not (0 < ctx.width * ctx.height <= 1920 * 1080):
                raise ValueError("Expected H.264 up to 1080p")
            ctx.options = {"max_pixels": str(1920 * 1080)}
            ctx.thread_count = 2
            count = stream.frames
            if not 4 <= count <= 1800:
                raise ValueError("Expected 4 to 1800 frames")
            indices = {i * (count - 1) // 3 for i in range(4)}
            frames = []
            decoded = 0
            for index, frame in enumerate(container.decode(stream)):
                decoded += 1
                if decoded > count or frame.width * frame.height > 1920 * 1080:
                    raise ValueError("Unexpected stream dimensions or length")
                if index in indices:
                    pixels = frame.reformat(width=SIZE, height=SIZE, format="rgb24").to_ndarray()
                    frames.append(pixels.tobytes())
            if decoded != count or len(frames) != 4:
                raise ValueError("Incomplete video")
            return bytes([bool(container.streams.audio)]) + b"".join(frames)


if __name__ == "__main__":
    try:
        sys.stdout.buffer.write(decode(sys.argv[1]))
    except (OSError, ValueError, av.error.FFmpegError):
        sys.exit(2)
