# Implemented platform HTTP API

Interactive request and response schemas are available at the local FastAPI server's /docs. All application routes below use /api/v1. This document describes the platform interface. The shared inference queue and callback contract still requires agreement with the ML owner.

| Routes | Access and behavior |
|---|---|
| POST /login, POST /logout, GET /session | Manage the HTTP-only analyst session |
| POST /jobs, GET /jobs, GET /jobs/{id} | Analyst media submission, recent jobs and report |
| POST /uploads, PUT /uploads/{id}/{index}, POST /uploads/{id}/finish | Analyst upload plan, fixed-size multipart chunks and finalization |
| GET /jobs/{id}/proof/{index}, GET /jobs/{id}/frames/{index} | Analyst byte-block and decoded-frame proofs |
| POST /verify | Public multipart certificate and optional media comparison |
| GET /keys, GET /health | Public trusted signing keys and service health |
| GET /audit, GET /monitor | Analyst audit pagination and runtime counts |

The unsigned envelope contains the key ID and base64 Ed25519 signature. The signed payload is sorted-key ASCII JSON with compact separators. A SHA-256 fingerprint identifies each raw public key. Leaf hashes prefix bytes with 0x00. Internal hashes prefix the two raw child digests with 0x01. Odd levels duplicate the last node. Raw-file SHA-256 is calculated independently. Frame certificates explicitly record normalization and the frame coverage limit.

GET /dashboard returns catalog-wide totals for signed records, submissions, queued jobs, mock inconclusive results and unavailable inference. Analyst and reviewer sessions can read this endpoint.
