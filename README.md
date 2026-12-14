# VeriStream

An analyst workspace for signed media provenance and video inspection. Upload WAV, MP4 or WebM, inspect the signed ingestion record, export its certificate, and verify the original file independently in the public verification view. The forensics workbench plays the uploaded original and shows decoded frame previews with their signed inclusion proofs. Those proofs establish integrity of the processed frame samples; they do not establish whether the depicted content is authentic.

The interface uses the MIT-licensed [Liquid Glass UI](https://github.com/bilalgursen/liquid-glass) WebGL layer for its refracting controls. The copied component sources and license are in `frontend/src/components/liquid-glass/`.

## Local development

Use Python 3.11 or 3.12, FFmpeg, and Node.js 22. From the repository root:

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r backend/requirements.txt
read -rs -p "Analyst password (12+ characters): " ANALYST_PASSWORD  # Bash
export ANALYST_PASSWORD
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```sh
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Open the local URL printed by Vite. Choose **Analyze media**, sign in with the password you set, and upload a file. From its record, download the certificate. In **Verification**, select the certificate and original file to check both the signature and digest. Local development uses SQLite and disk under the ignored `data/` directory.

### Optional ML video preview

The platform can hand MP4 jobs to the v1 Redis Streams adapter. The preview API requires the exact evaluated checkpoint described in `ml_engine/README.md`; checkpoints are not committed. With the ML Python dependencies installed and that checkpoint available, start the host preview API with `VERISTREAM_CHECKPOINT=/absolute/path/to/baseline.pt VERISTREAM_PORT=8766 python ml_engine/v1_preview.py`. Set `ML_QUEUE_ENABLED=true` in the local environment and start Compose with `docker compose --profile ml up --build`. The ML adapter uses `host.docker.internal:8766` by default. Results appear on the provenance record when the platform worker consumes the results stream. Only H.264 MP4 is scored; the score is experimental and uncalibrated, with no audio analysis or verdict. Without the preview service or checkpoint, the UI reports inference unavailable and does not invent a score.

## Documentation

- [Architecture](docs/ARCHITECTURE.md) and [platform API](docs/API_CONTRACT.md)
- [Schema](docs/DATABASE_SCHEMA.md) and [security](docs/SECURITY.md)
- [Deployment](docs/DEPLOYMENT.md) and [commands](docs/COMMANDS.md)
- [Implementation status](docs/TASKS.md) and [development log](docs/DEVELOPMENT_LOG.md)
- [Collaboration rules](AGENTS.md)

Local Compose binds to loopback and requires login by default. Only use LOCAL_NO_AUTH=true for isolated local demonstrations. Production rejects this setting. Production workspaces use a unique secret key, allow ten stored uploads and expire uploads after seven days through the worker. Keep the key private. Frame fingerprints establish recorded integrity.

## Inspect a video

For AWS staging, use a separate production database and queue. Set APP_MODE=production, LOCAL_NO_AUTH=false, DATABASE_URL, REDIS_URL, AWS_REGION, VERISTREAM_BUCKET, S3_ENDPOINT (regional hostname), and SIGNING_KEY_FILE (mounted Ed25519 key) on the API and worker. Use HTTPS, private networking and IAM roles. Both services need the same signing key and persistent state. Run the worker for expiry. The local Compose stack and Vite preview proxy are for development only. The storage template in infrastructure/media.yaml does not deploy an application. Keep scoring disabled until the model service is validated.

Run `docker compose up -d --build` with your local environment configured. Open http://localhost:8080/#engine and select a video. The page runs Akarsh’s four-frame decoder and shows brightness for each sample. A labeled conversion covers up to 60 seconds for incompatible files. Scoring requires the separate trained preview and ML queue. Sampling alone cannot identify edits.
