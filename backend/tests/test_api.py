"""End to end API tests using real credentials produced by the browser pipeline (frontend/public/seed.json)."""

import base64
import copy
import json
import os
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import merkle, crypto

SEED = json.loads((Path(__file__).resolve().parents[2] / "frontend" / "public" / "seed.json").read_text())


@pytest.fixture()
def client(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setenv("STATE_DIR", tmp)
        monkeypatch.setenv("WEB_DIR", os.path.join(tmp, "no-web"))
        import importlib
        import backend.app.main as main

        importlib.reload(main)
        yield TestClient(main.app)


def submission(record):
    return {"manifest": record["manifest"], "signature": record["entry"]["signature"], "features": record["features"]}


def test_append_prove_and_search(client):
    for r in SEED:
        res = client.post("/api/v1/entries", json=submission(r))
        assert res.status_code == 201, res.text
    sth = client.get("/api/v1/log/sth").json()
    assert sth["tree_size"] == len(SEED)
    head = {k: sth[k] for k in ("log_key", "root_hash", "timestamp", "tree_size")}
    assert crypto.verify(sth["log_key"], sth["signature"], crypto.canonical(head))

    root = bytes.fromhex(sth["root_hash"])
    for i in range(len(SEED)):
        rec = client.get(f"/api/v1/entries/{i}").json()
        leaf = merkle.leaf_hash(crypto.canonical(rec["entry"]))
        proof = client.get(f"/api/v1/log/proof/inclusion?index={i}&tree_size={sth['tree_size']}").json()["proof"]
        assert merkle.verify_inclusion(i, sth["tree_size"], leaf, [bytes.fromhex(p) for p in proof], root)

    old = merkle.root([merkle.leaf_hash(crypto.canonical(client.get(f"/api/v1/entries/{i}").json()["entry"])) for i in range(2)])
    proof = client.get(f"/api/v1/log/proof/consistency?first=2&second={sth['tree_size']}").json()["proof"]
    assert merkle.verify_consistency(2, sth["tree_size"], old, root, [bytes.fromhex(p) for p in proof])

    target = SEED[3]
    hits = client.post("/api/v1/search", json={"embedding": target["features"]["embedding"], "phash": target["manifest"]["fingerprints"]["phash"], "k": 3}).json()
    assert hits[0]["index"] == 3 and hits[0]["cosine"] > 0.999 and hits[0]["hamming"] == 0
    found = client.get(f"/api/v1/entries/by-sha256/{target['manifest']['asset']['sha256']}").json()["record"]
    assert found["index"] == 3


def test_rejects_tampering(client):
    r = SEED[0]
    forged = submission(r)
    forged["manifest"] = copy.deepcopy(r["manifest"])
    forged["manifest"]["claim"]["caption"] = "A different story"
    assert "signature" in client.post("/api/v1/entries", json=forged).json()["detail"]

    swapped = submission(r)
    swapped["features"] = dict(r["features"], embedding=SEED[1]["features"]["embedding"])
    assert "embedding" in client.post("/api/v1/entries", json=swapped).json()["detail"]

    thumb = bytearray(base64.b64decode(r["features"]["thumb"]))
    thumb[5000] ^= 0xFF
    bad_tiles = submission(r)
    bad_tiles["features"] = dict(r["features"], thumb=base64.b64encode(bytes(thumb)).decode())
    assert "tile" in client.post("/api/v1/entries", json=bad_tiles).json()["detail"]

    assert client.post("/api/v1/entries", json=submission(r)).status_code == 201
    assert "already" in client.post("/api/v1/entries", json=submission(r)).json()["detail"]


def test_proof_bounds(client):
    assert client.get("/api/v1/log/proof/inclusion?index=0&tree_size=1").status_code == 400
    assert client.get("/api/v1/health").json()["service"] == "veristream"


def test_media_relay_only_serves_nasa_images(client):
    for url in ("https://evil.test/a.jpg", "http://127.0.0.1/a.jpg", "https://images-assets.nasa.gov@evil.test/image/a.jpg", "https://images-assets.nasa.gov/image/a.txt"):
        assert client.get("/media", params={"url": url}).status_code == 403
