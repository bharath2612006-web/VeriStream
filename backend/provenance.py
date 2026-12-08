"""Versioned byte-range inclusion proofs and signed ingestion manifests."""

import base64
import hashlib
import json
import os
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

BLOCK = 1024 * 1024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def parent(left, right):
    return digest(b"\x01" + bytes.fromhex(left) + bytes.fromhex(right))


def levels(leaves):
    tree = [leaves]
    while len(tree[-1]) > 1:
        row = tree[-1]
        tree.append(
            [
                parent(row[i], row[min(i + 1, len(row) - 1)])
                for i in range(0, len(row), 2)
            ]
        )
    return tree


def inspect_stream(stream):
    total, leaves, size = hashlib.sha256(), [], 0
    while True:
        block = stream.read(BLOCK)
        if not block:
            break
        total.update(block)
        size += len(block)
        leaves.append(digest(b"\x00" + block))
    if not leaves:
        raise ValueError("Empty media")
    return total.hexdigest(), leaves, size


def proof(leaves, index):
    path = []
    for row in levels(leaves)[:-1]:
        peer = min(index ^ 1, len(row) - 1)
        path.append({"side": "left" if index % 2 else "right", "hash": row[peer]})
        index //= 2
    return path


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode()


def keypair(folder):
    configured = os.getenv("SIGNING_KEY_FILE")
    path = Path(configured) if configured else folder / "signing.key"
    if not configured and not path.exists():
        key = Ed25519PrivateKey.generate()
        raw = key.private_bytes(
            serialization.Encoding.Raw,
            serialization.PrivateFormat.Raw,
            serialization.NoEncryption(),
        )
        temp = folder / (os.urandom(12).hex() + ".key")
        with os.fdopen(
            os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
        ) as handle:
            handle.write(raw)
        try:
            os.link(temp, path)
        except FileExistsError:
            pass
        finally:
            temp.unlink()
    return Ed25519PrivateKey.from_private_bytes(path.read_bytes())


def public_bytes(key):
    return key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )


def certificate(key, manifest):
    return {
        "manifest": manifest,
        "key_id": digest(public_bytes(key)),
        "signature": base64.b64encode(key.sign(canonical(manifest))).decode(),
    }


def verify(cert, trusted):
    try:
        pub = trusted[cert["key_id"]]
        Ed25519PublicKey.from_public_bytes(pub).verify(
            base64.b64decode(cert["signature"], validate=True),
            canonical(cert["manifest"]),
        )
        return True
    except (ValueError, KeyError, TypeError, InvalidSignature):
        return False
