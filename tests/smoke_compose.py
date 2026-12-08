"""Exercise the running gateway, SQL catalog, object store and background worker."""

import io
import json
import os
import time
import wave

import httpx


def main():
    sample = io.BytesIO()
    with wave.open(sample, "wb") as audio:
        audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(1600))
    with httpx.Client(base_url="http://127.0.0.1:8080/api/v1", timeout=10) as client:
        client.post(
            "/login", json={"password": os.environ["ANALYST_PASSWORD"]}
        ).raise_for_status()
        receipt = client.post(
            "/jobs", files={"media": ("synthetic-smoke.wav", sample.getvalue())}
        )
        receipt.raise_for_status()
        job = receipt.json()["id"]
        for _ in range(30):
            response = client.get("/jobs/" + job)
            response.raise_for_status()
            record = response.json()
            if record["status"] != "queued":
                break
            time.sleep(1)
        assert record["status"] == "complete", record["status"]
        assert record["result"]["source"] == "demo"
        checked = client.post(
            "/verify",
            data={"certificate": json.dumps(record["certificate"])},
            files={"media": ("synthetic-smoke.wav", sample.getvalue())},
        )
        checked.raise_for_status()
        assert checked.json() == {"signature_valid": True, "file_matches": True}
        assert client.get("/monitor").json()["storage"] == "MinIO"
        print(
            "Compose upload, worker completion, MinIO storage and signed verification passed"
        )


if __name__ == "__main__":
    main()
