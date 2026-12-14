import io
import json
import os
import tempfile

state = tempfile.TemporaryDirectory()
os.environ.update(
    STATE_DIR=state.name, ANALYST_PASSWORD="test-fixture-only-password", APP_MODE="demo"
)
from fastapi.testclient import TestClient
from backend.api import app
from backend import provenance as p
from backend import service as s

client = TestClient(app)
V = "/api/v1"


def test_private_workspaces(monkeypatch):
    monkeypatch.setattr(s, "MODE", "production")
    monkeypatch.delenv("LOCAL_NO_AUTH", raising=False)
    a, b = [TestClient(app, base_url="https://testserver") for _ in range(2)]
    for user in (a, b):
        key = user.post(V + "/workspaces", json={}).json()["key"]
        assert user.post(V + "/login", json={"password": key}).status_code == 200
    job = a.post(V + "/jobs", files={"media": ("clip.wav", b"RIFF0000WAVE" + bytes(64))}).json()["id"]
    path = V + "/jobs/" + job
    assert a.get(path).status_code == 200
    assert b.get(V + "/jobs").json() == []
    assert b.get(V + "/dashboard").json()["total"] == 0
    assert b.get(V + "/audit").json() == []
    for suffix in ("", "/media", "/samples", "/proof/0", "/frames/0/image"):
        assert b.get(path + suffix).status_code == 404
    assert b.delete(path).status_code == 404
    assert a.delete(path).status_code == 200
    assert a.get(path).status_code == 404


def test_timeout_and_retention():
    from sqlalchemy import insert
    import time
    with s.engine.begin() as db:
        for name, age in [("expired-test", 8 * 86400), ("timeout-test", 1200)]:
            db.execute(insert(s.jobs).values(id=name, created=time.time()-age, status="inference_queued"))
            db.execute(insert(s.ownership).values(job=name, owner="fixture"))
    s.maintain()
    with s.engine.connect() as db:
        assert db.scalar(s.jobs.select().where(s.jobs.c.id == "expired-test")) is None
        assert db.execute(s.jobs.select().where(s.jobs.c.id == "timeout-test")).one().status == "inference_unavailable"
    s.remove_job("timeout-test")


def test_merkle_odd_leaves():
    _, leaves, _ = p.inspect_stream(io.BytesIO(b"x" * (2 * p.BLOCK + 1)))
    for i, leaf in enumerate(leaves):
        root = leaf
        for node in p.proof(leaves, i):
            root = (
                p.parent(node["hash"], root)
                if node["side"] == "left"
                else p.parent(root, node["hash"])
            )
        assert root == p.levels(leaves)[-1][0]


def test_ingest_verify_and_logout():
    assert client.get(V + "/jobs").status_code == 401
    assert client.post(V + "/login", json={"password": "wrong"}).status_code == 401
    assert client.post(V + "/login", json={"password": s.PASSWORD}).status_code == 200
    wav = b"RIFF" + bytes(4) + b"WAVE" + bytes(64)
    assert (
        client.post(V + "/jobs", files={"media": ("bad.wav", b"unknown")}).status_code
        == 415
    )
    job = client.post(V + "/jobs", files={"media": ("fixture.wav", wav)}).json()["id"]
    record = client.get(V + "/jobs/" + job).json()
    assert record["status"] == "complete" and record["result"]["source"] == "demo"
    cert = record["certificate"]
    assert client.get(f"{V}/jobs/{job}/proof/1").status_code == 404
    for sample, expected in [(wav, True), (wav + b"x", False)]:
        result = client.post(
            V + "/verify",
            data={"certificate": json.dumps(cert)},
            files={"media": ("fixture.wav", sample)},
        ).json()
        assert result == {"signature_valid": True, "file_matches": expected}
    cert["manifest"]["size"] += 1
    assert not client.post(
        V + "/verify", data={"certificate": json.dumps(cert)}
    ).json()["signature_valid"]
    assert client.get(V + "/monitor").json()["jobs_by_status"]["complete"] >= 1
    assert client.get(V + "/audit?search=media_ingested").json()
    client.post(V + "/logout")
    assert client.get(V + "/jobs").status_code == 401


def test_production_cannot_claim_demo_result(monkeypatch):
    from sqlalchemy import insert, select

    with s.engine.begin() as db:
        db.execute(insert(s.jobs).values(id="production-test", status="queued"))
    monkeypatch.setattr(s, "MODE", "production")
    s.process("production-test")
    with s.engine.connect() as db:
        assert (
            db.scalar(select(s.jobs.c.status).where(s.jobs.c.id == "production-test"))
            == "inference_unavailable"
        )


def test_resumable_upload_retries():
    client.post(V + "/login", json={"password": s.PASSWORD})
    data = b"RIFF0000WAVE" + bytes(24)
    plan = client.post(
        V + "/uploads", json={"name": "chunked.wav", "size": len(data)}
    ).json()
    path = V + "/uploads/" + plan["id"]
    assert client.post(path + "/finish").status_code == 409
    for _ in range(2):
        assert (
            client.put(path + "/0", files={"part": ("part", data)}).status_code == 200
        )
    assert (
        client.put(path + "/0", files={"part": ("part", b"x" * len(data))}).status_code
        == 409
    )
    job = client.post(path + "/finish").json()
    assert client.post(path + "/finish").json() == job
    assert client.get(V + "/jobs/" + job["id"]).json()["status"] == "complete"
    client.post(V + "/logout")


def test_frame_inclusion_from_synthetic_video(tmp_path):
    import shutil
    import subprocess
    import pytest
    from backend.frames import frame_record

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is required to exercise the decoder")
    source = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=blue:s=32x32:r=2:d=1",
            "-c:v",
            "mpeg4",
            str(source),
        ],
        check=True,
    )
    record = frame_record(
        "fixture", {"sha256": p.digest(source.read_bytes())}, source, s.key
    )
    assert len(record["leaves"]) == 2
    assert (
        record["certificate"]["manifest"]["merkle_root"]
        == p.levels(record["leaves"])[-1][0]
    )
    assert p.verify(record["certificate"], s.trusted_keys())


def test_reviewer_read_only(monkeypatch):
    monkeypatch.setenv("REVIEWER_PASSWORD", "synthetic-review-password")
    assert (
        client.post(
            V + "/login", json={"password": "synthetic-review-password"}
        ).json()["role"]
        == "reviewer"
    )
    assert client.get(V + "/session").json()["role"] == "reviewer"
    assert client.get(V + "/jobs").status_code == 200
    assert (
        client.post(V + "/uploads", json={"name": "example", "size": 5}).status_code
        == 403
    )
    client.post(V + "/logout")


def test_trust_registry_rotation_and_revocation(monkeypatch, tmp_path):
    import base64
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    old = Ed25519PrivateKey.generate()
    public = p.public_bytes(old)
    registry = tmp_path / "registry.json"
    monkeypatch.setenv("TRUST_REGISTRY", str(registry))
    cert = p.certificate(old, {"version": 1, "sha256": "test"})
    registry.write_text(
        json.dumps({"trusted": [base64.b64encode(public).decode()], "revoked": []})
    )
    assert p.verify(cert, s.trusted_keys())
    registry.write_text(
        json.dumps(
            {
                "trusted": [base64.b64encode(public).decode()],
                "revoked": [p.digest(public)],
            }
        )
    )
    assert not p.verify(cert, s.trusted_keys())
