"""The transparency log: an append-only SQLite table of entries plus RFC 9162 proofs over them."""

import base64
import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from . import crypto, merkle

GRID, THUMB, COLOR, EMBED_DIM = 16, 128, 32, 1280
MAX_PREVIEW = 256 * 1024


class Rejected(ValueError):
    pass


def tile_bytes(thumb: bytes, t: int) -> bytes:
    size = THUMB // GRID
    ty, tx = divmod(t, GRID)
    rows = [thumb[(ty * size + y) * THUMB + tx * size:(ty * size + y) * THUMB + tx * size + size] for y in range(size)]
    return bytes([ty, tx]) + b"".join(rows)


def tile_root(thumb: bytes) -> str:
    return merkle.root([merkle.leaf_hash(tile_bytes(thumb, t)) for t in range(GRID * GRID)]).hex()


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def b64(s: str, size: int | None = None, limit: int | None = None) -> bytes:
    try:
        raw = base64.b64decode(s, validate=True)
    except (ValueError, TypeError) as exc:
        raise Rejected("feature is not valid base64") from exc
    if size is not None and len(raw) != size:
        raise Rejected(f"feature must be {size} bytes")
    if limit is not None and len(raw) > limit:
        raise Rejected("preview too large")
    return raw


def check_submission(manifest: dict, signature: str, features: dict) -> None:
    """Everything the server can check without ever seeing the media itself."""
    try:
        if manifest["v"] != 1 or manifest["type"] != "veristream/manifest":
            raise Rejected("unsupported manifest version")
        key = manifest["publisher"]["key"]
        fp = manifest["fingerprints"]
        message = crypto.canonical(manifest)
    except (KeyError, TypeError) as exc:
        raise Rejected("manifest is missing required fields") from exc
    except ValueError as exc:
        raise Rejected(str(exc)) from exc
    if not crypto.verify(key, signature, message):
        raise Rejected("signature does not verify against the publisher key")
    emb = b64(features.get("embedding", ""), EMBED_DIM)
    thumb = b64(features.get("thumb", ""), THUMB * THUMB)
    color = b64(features.get("color", ""), COLOR * COLOR * 3)
    preview = b64(features.get("preview", ""), limit=MAX_PREVIEW)
    if sha(emb) != fp["embedding"]["sha256"]:
        raise Rejected("embedding does not match its commitment")
    if sha(color) != fp["color_sha256"]:
        raise Rejected("colour thumbnail does not match its commitment")
    if sha(preview) != fp["preview_sha256"]:
        raise Rejected("preview does not match its commitment")
    if tile_root(thumb) != fp["tiles"]["root"]:
        raise Rejected("tile Merkle root does not match")


def dequantize(raw: bytes) -> np.ndarray:
    v = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    n = np.linalg.norm(v)
    return v / n if n else v


class Log:
    def __init__(self, state: Path):
        state.mkdir(parents=True, exist_ok=True)
        self.key = crypto.load_or_create_key(state / "log.key")
        self.public = crypto.raw_public(self.key).hex()
        self.db = sqlite3.connect(state / "log.db", check_same_thread=False)
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS entries (
                idx INTEGER PRIMARY KEY, leaf BLOB NOT NULL, entry TEXT NOT NULL, manifest TEXT NOT NULL,
                features TEXT NOT NULL, sha256 TEXT NOT NULL, manifest_sha256 TEXT UNIQUE NOT NULL,
                phash TEXT NOT NULL, embedding BLOB NOT NULL)"""
        )
        self.db.execute("CREATE INDEX IF NOT EXISTS by_sha ON entries(sha256)")
        self.lock = threading.Lock()
        rows = self.db.execute("SELECT leaf, embedding FROM entries ORDER BY idx").fetchall()
        self.leaves = [bytes(r[0]) for r in rows]
        self.vectors = np.stack([dequantize(bytes(r[1])) for r in rows]) if rows else np.zeros((0, EMBED_DIM), np.float32)

    # --- writes -------------------------------------------------------
    def append(self, manifest: dict, signature: str, features: dict) -> dict:
        check_submission(manifest, signature, features)
        manifest_sha = sha(crypto.canonical(manifest))
        entry = {"v": 1, "manifest_sha256": manifest_sha, "signature": signature,
                 "key": manifest["publisher"]["key"], "logged_at": int(time.time() * 1000)}
        leaf = merkle.leaf_hash(crypto.canonical(entry))
        emb = base64.b64decode(features["embedding"])
        with self.lock:
            idx = len(self.leaves)
            try:
                self.db.execute(
                    "INSERT INTO entries VALUES (?,?,?,?,?,?,?,?,?)",
                    (idx, leaf, json.dumps(entry), json.dumps(manifest), json.dumps(features),
                     manifest["asset"]["sha256"], manifest_sha, manifest["fingerprints"]["phash"], emb),
                )
                self.db.commit()
            except sqlite3.IntegrityError as exc:
                raise Rejected("this exact credential is already in the log") from exc
            self.leaves.append(leaf)
            self.vectors = np.vstack([self.vectors, dequantize(emb)[None, :]])
        return self.get(idx)

    # --- reads --------------------------------------------------------
    def _record(self, row) -> dict:
        return {"index": row[0], "entry": json.loads(row[1]), "manifest": json.loads(row[2]), "features": json.loads(row[3])}

    def get(self, idx: int) -> dict | None:
        row = self.db.execute("SELECT idx, entry, manifest, features FROM entries WHERE idx=?", (idx,)).fetchone()
        return self._record(row) if row else None

    def page(self, offset: int, limit: int) -> list[dict]:
        rows = self.db.execute(
            "SELECT idx, entry, manifest, features FROM entries ORDER BY idx LIMIT ? OFFSET ?", (limit, offset)
        ).fetchall()
        return [self._record(r) for r in rows]

    def by_sha256(self, digest: str) -> dict | None:
        row = self.db.execute(
            "SELECT idx, entry, manifest, features FROM entries WHERE sha256=? ORDER BY idx LIMIT 1", (digest,)
        ).fetchone()
        return self._record(row) if row else None

    def search(self, embedding: bytes, phash: str, k: int) -> list[dict]:
        """Exact cosine search. Swap for pgvector/FAISS HNSW once the log holds millions of entries."""
        if not self.leaves:
            return []
        q = dequantize(embedding)
        scores = self.vectors @ q
        order = np.argsort(-scores)[:k]
        hashes = dict(self.db.execute("SELECT idx, phash FROM entries").fetchall())
        q_bits = int(phash, 16)
        return [{"index": int(i), "cosine": float(scores[i]), "hamming": (q_bits ^ int(hashes[int(i)], 16)).bit_count()} for i in order]

    def sth(self) -> dict:
        with self.lock:
            leaves = list(self.leaves)
        head = {"log_key": self.public, "root_hash": merkle.root(leaves).hex(),
                "timestamp": int(time.time() * 1000), "tree_size": len(leaves)}
        return {**head, "signature": crypto.sign_b64(self.key, crypto.canonical(head))}

    def inclusion(self, idx: int, size: int) -> list[str]:
        if not 0 <= idx < size <= len(self.leaves):
            raise Rejected("index or tree size out of range")
        return [h.hex() for h in merkle.inclusion_proof(self.leaves[:size], idx)]

    def consistency(self, first: int, second: int) -> list[str]:
        if not 0 < first <= second <= len(self.leaves):
            raise Rejected("tree sizes out of range")
        return [h.hex() for h in merkle.consistency_proof(self.leaves[:second], first)]
