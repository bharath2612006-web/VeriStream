"""Fixed-size resumable uploads for the single-analyst workspace."""

import contextlib
import fcntl
import json
import os
import re
import secrets
import shutil
import time
from pathlib import Path

from fastapi import HTTPException

CHUNK = 4 * 1024 * 1024
MAX_SIZE = 64 * 1024 * 1024


@contextlib.contextmanager
def lock(path):
    with path.open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def begin(root, name, size):
    base = root / "incoming"
    base.mkdir(exist_ok=True, mode=0o700)
    with lock(base / ".lock"):
        active = []
        for item in base.iterdir():
            if item.is_dir():
                if time.time() - item.stat().st_mtime > 86400:
                    shutil.rmtree(item)
                elif not (item / "done").exists():
                    active.append(item)
        if len(active) >= 32:
            raise HTTPException(429, "Too many active uploads")
        upload_id = secrets.token_hex(16)
        folder = base / upload_id
        folder.mkdir(mode=0o700)
        (folder / "meta.json").write_text(json.dumps({"name": name, "size": size}))
    return {"id": upload_id, "chunk_size": CHUNK}


def locate(root, upload_id):
    if not re.fullmatch("[0-9a-f]{32}", upload_id):
        raise HTTPException(404, "Unknown upload")
    folder = root / "incoming" / upload_id
    if not folder.is_dir():
        raise HTTPException(404, "Upload missing or expired")
    return folder


def part(folder, index, stream, length):
    size = json.loads((folder / "meta.json").read_text())["size"]
    expected = min(CHUNK, size - index * CHUNK)
    if index < 0 or expected <= 0 or length != expected:
        raise HTTPException(422, "Unexpected chunk length or index")
    with lock(folder / ".lock"):
        if (folder / "done").exists():
            raise HTTPException(409, "Upload already finalized")
        target = folder / str(index)
        temp = folder / "part.tmp"
        with temp.open("wb") as out:
            shutil.copyfileobj(stream, out)
        if target.exists():
            import filecmp

            if not filecmp.cmp(target, temp, shallow=False):
                temp.unlink()
                raise HTTPException(409, "Chunk conflicts with existing data")
        os.replace(temp, target)
    return {"index": index}
