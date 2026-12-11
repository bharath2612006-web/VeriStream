# VeriStream

An analyst workspace for signed media provenance and multimodal forensics. Upload WAV, MP4 or WebM, inspect the signed ingestion record, export its certificate, and verify the original file independently in the public verification view. The forensics workbench runs a labeled synthetic fixture. Live uploads receive real cryptographic results.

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

## Documentation

- [Architecture](docs/ARCHITECTURE.md) and [platform API](docs/API_CONTRACT.md)
- [Schema](docs/DATABASE_SCHEMA.md) and [security](docs/SECURITY.md)
- [Deployment](docs/DEPLOYMENT.md) and [commands](docs/COMMANDS.md)
- [Implementation status](docs/TASKS.md) and [development log](docs/DEVELOPMENT_LOG.md)
- [Collaboration rules](AGENTS.md)
