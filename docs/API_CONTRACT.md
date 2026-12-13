# Implemented platform HTTP API

Interactive request and response schemas are available at the local FastAPI server's /docs. All application routes below use /api/v1. This document describes the platform interface. The shared inference queue and callback contract still requires agreement with the ML owner.

| Routes | Access and behavior |
|---|---|
| POST /login, POST /logout, GET /session | Manage the HTTP-only analyst session |
| POST /jobs, GET /jobs, GET /jobs/{id}, GET /jobs/{id}/media | Analyst media submission, recent jobs with media types, report and range-enabled original video playback |
| POST /uploads, PUT /uploads/{id}/{index}, POST /uploads/{id}/finish | Analyst upload plan, fixed-size multipart chunks and finalization |
| GET /jobs/{id}/proof/{index}, GET /jobs/{id}/frames/{index}, GET /jobs/{id}/frames/{index}/image | Analyst byte-block proof, decoded-frame proof and on-demand JPEG preview from the stored original |
| POST /verify | Public multipart certificate and optional media comparison |
| GET /keys, GET /health | Public trusted signing keys and service health |
| GET /audit, GET /monitor | Analyst audit pagination and runtime counts |

The unsigned envelope contains the key ID and base64 Ed25519 signature. The signed payload is sorted-key ASCII JSON with compact separators. A SHA-256 fingerprint identifies each raw public key. Leaf hashes prefix bytes with 0x00. Internal hashes prefix the two raw child digests with 0x01. Odd levels duplicate the last node. Raw-file SHA-256 is calculated independently. Frame certificates explicitly record normalization and the frame coverage limit.

When `ML_QUEUE_ENABLED=true`, MP4 uploads are published to the v1 preview Redis stream using the request schema in `ml_engine/contracts_draft/job-request.schema.json`. The platform result consumer persists the adapter response from `veristream:v1:results`; the platform catalog remains authoritative. Enable the `ml` Compose profile to run the friend-owned queue adapter. The preview API and its approved checkpoint must be running on port 8766. The current preview returns an experimental, uncalibrated video score only; audio analysis, verdicts, heatmaps and embeddings are not available. WAV and WebM do not receive an ML score through this adapter.

GET /dashboard returns catalog-wide totals for signed records, submissions, queued jobs, mock inconclusive results and unavailable inference. Analyst and reviewer sessions can read this endpoint.
