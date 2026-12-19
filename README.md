# VeriStream

**Content credentials that survive the share button.** A publisher signs a photo when they release it. Anyone who later receives a copy, compressed by a chat app, resized, cropped or edited, can check whether it is the image that was published, who signed it, whether the public record has been tampered with, and exactly which parts of the picture were changed.

VeriStream combines three ideas that each fail on their own:

| Layer | Technique | Alone it… |
|---|---|---|
| **Hard binding** | SHA-256 of the exact bytes, signed with Ed25519 | …breaks the moment a JPEG is re-saved |
| **Soft binding** | MobileNetV2 CNN embedding + DCT perceptual hash, nearest-neighbour search | …can say "looks like" but not "was signed by" |
| **Accountability** | RFC 9162 Merkle transparency log with signed tree heads, inclusion and consistency proofs | …only records, it does not recognise |
| **Localization** | 16×16 signed tile map (Merkle-committed), NCC crop alignment, robust residual thresholding | …needs the other three to know what to compare against |

Together they answer the question newsrooms, fact-checkers and platforms actually ask: *"Is this the photo they published, and if not, what changed?"* This is the same split the industry [C2PA / Content Credentials](https://c2pa.org) standard makes between hard and soft bindings, with a Certificate-Transparency-style log so nobody has to trust the database operator.

> Privacy by design: images never leave the user's browser. Hashing, fingerprinting, the neural network and signing all run client-side. The log only stores hashes, a 1280-number embedding, a 128×128 grey thumbnail and a small preview, each committed to by the signature.

## Try it

- **Hosted demo:** runs entirely in the browser with an in-browser log seeded with five signed sample photos. Open *Verify* and click any sample.
- **Locally with the API server:** see below.

Seven sample copies are included, each exercising a different path: an object removed from a portrait, a rocket duplicated on a launch pad, a recoloured cup, a chat-app recompression, a crop, an untouched original and an image nobody ever signed.

## Run it locally

Requirements: Python 3.11+, Node.js 20+.

```sh
# 1. Web app
cd frontend
npm ci
sh scripts/fetch-model.sh      # downloads MobileNetV2 weights (14 MB, Apache 2.0) into public/model
npm run build
cd ..

# 2. API + web server
python -m venv .venv && . .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --port 8000
```

Open http://127.0.0.1:8000. The header shows **Server log** when the app talks to the FastAPI transparency log, and **Browser log** when it runs standalone (static hosting). For front-end development run `npm run dev` in `frontend/` alongside uvicorn; Vite proxies `/api` to port 8000.

With Docker: `docker compose up --build`, then open http://127.0.0.1:8080.

**Cloudflare Workers (free plan):** in the Cloudflare dashboard go to *Workers & Pages → Create → Import a repository*, pick this repository, keep the root directory empty and set:

| Setting | Value |
|---|---|
| Build command | `cd frontend && npm ci && sh scripts/fetch-model.sh && npm run build` |
| Deploy command | `npx wrangler deploy` |

`wrangler.jsonc` deploys `frontend/dist` as static assets (no Worker script), `scripts/fetch-model.sh` downloads the model weights during the build, `frontend/.nvmrc` pins Node 22 and `public/_headers` caches the model and assets. Only static files are served, so the deployed app uses the in-browser log; run the FastAPI server locally or with Docker to show the server log.

**Static hosting** (no API): `npm run build` and upload `frontend/dist/`. The app falls back to the in-browser log. For hosts that only serve text files, run `node scripts/static-model.mjs` after the build to store the weight shards as base64 text.

## Tests

```sh
python -m pytest -q backend/tests          # Merkle proofs, canonical JSON, Ed25519, full API round trip
cd frontend && npx vitest run              # RFC 9162 proofs for trees of 1–33 leaves, tamper localization on sample edits
```

The Python and TypeScript implementations are cross-checked: the browser test suite writes shared vectors (`backend/tests/vectors.json`) and the API tests replay credentials that the real browser pipeline produced (`frontend/public/seed.json`), so a byte-level disagreement between the two sides fails CI.

## Repository layout

```
frontend/            React + TypeScript (Vite)
  src/core/          bytes & canonical JSON, merkle (RFC 9162), signing (Ed25519), imaging (DCT pHash),
                     fingerprint, localize (alignment + tamper map), manifest, ledger, pipeline
  src/ml/            embedder (MobileNetV2 in TensorFlow.js), lab (robustness evaluation, ROC, PCA)
  src/pages/         Verify, Publish, Transparency log, Model lab, How it works
  public/samples/    public-domain / CC0 sample photos and edited copies
  scripts/           fetch-model.sh, make-seed.mjs (regenerates the demo log with the real pipeline)
backend/app/         FastAPI transparency log: merkle.py, crypto.py, log.py, main.py
backend/tests/       pytest suite + shared test vectors
docs/                architecture, cryptography, machine learning, API, interview guide
ml_engine/           earlier deepfake-classifier research (see "Project history")
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md): components, data flow, trust boundaries
- [Cryptography](docs/CRYPTOGRAPHY.md): SHA-256, Ed25519, canonical JSON, RFC 9162 Merkle proofs, threat model
- [Machine learning](docs/MACHINE_LEARNING.md): embeddings, perceptual hashing, localization, evaluation and thresholds
- [API](docs/API.md): transparency log endpoints
- [Interview guide](docs/INTERVIEW_GUIDE.md): how to explain every part of this project in depth

## Project history

VeriStream started as a deepfake *detector*: a binary classifier (EfficientNet-B0 on FaceForensics++ frames, in `ml_engine/`) plus signed upload certificates. On the small subsets we could train on, the classifier stayed near chance (about 0.50–0.55 ROC-AUC on held-out validation clips), which matches what the research literature reports about detectors generalising poorly to new generators and compression levels. Rather than keep chasing a detection arms race, version 2 pivots to **provenance**: instead of guessing whether an unknown image is fake, it lets publishers vouch for real images and lets anyone confirm, robustly, whether a copy matches what was vouched for. The machine learning moved from "classify fake vs real" to "recognise the same image after real-world transformations", a problem it solves reliably.

## Limitations

- It cannot label an unregistered image fake; it can only confirm registered ones.
- A signature proves which key signed, not that the scene was real. Key trust needs a policy (a newsroom publishing its key fingerprint, or a certificate).
- The demo keeps the publisher's private key in browser storage; production would use a hardware-backed key (secure enclave, HSM, passkey).
- The hosted demo runs the log inside each visitor's browser. The shared, auditable log is the FastAPI service.
- Search is exact (brute-force cosine). At millions of entries use an ANN index (pgvector HNSW, FAISS).
- The tile map is 16×16; very small edits can hide in compression noise. Large geometric edits (big rotations, perspective) are not aligned.

## Credits

Sample images from scikit-image's data set: astronaut and Hubble deep field (NASA, public domain), rocket (SpaceX, public domain), coffee (Rachel Michetti, CC0), cat (Stéfan van der Walt, CC0), retina (Wikimedia, CC0). MobileNetV2 weights: Google, Apache 2.0. Libraries: @noble/ed25519 and @noble/hashes (MIT), TensorFlow.js (Apache 2.0), pyca/cryptography, FastAPI, NumPy.

Built by Bharath (platform, cryptography) and Akarsh (machine learning).
