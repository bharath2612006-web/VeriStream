# Architecture

```
 Publisher's browser                         Transparency log (FastAPI)                 Verifier's browser
 ───────────────────                         ──────────────────────────                 ──────────────────
 file ─► SHA-256 ─┐                           POST /entries                              file ─► SHA-256 ──► GET /entries/by-sha256
 pixels ─► pHash  │                            ├ verify Ed25519 signature               pixels ─► pHash ─┐
        ─► 128² tile map ─► Merkle root        ├ recheck every commitment                      ─► tiles  │
        ─► MobileNetV2 ─► 1280-d embedding     ├ append leaf, update tree                      ─► MobileNetV2
 manifest = {hashes, claim, publisher key}     └ return record                          POST /search (embedding, pHash) ─► candidates
 Ed25519 sign(canonical(manifest)) ──────────► SQLite: entries + embeddings             GET /entries/{i}, /log/sth, /log/proof/*
                                               GET /log/sth  (signed tree head)          verify signature, commitments, STH,
                                               GET /log/proof/inclusion|consistency      inclusion, consistency (witness)
                                                                                         align + compare tiles ─► verdict + heat map
```

## Components

**Web app (`frontend/`)**: React + TypeScript, built with Vite. All media processing happens here:

- `core/bytes.ts`: hex/base64, SHA-256 (WebCrypto with a `@noble/hashes` fallback), canonical JSON.
- `core/signing.ts`: Ed25519 via `@noble/ed25519`.
- `core/merkle.ts`: RFC 9162 tree hash, inclusion and consistency proofs and their verifiers.
- `core/imaging.ts`: deterministic area resampling, 2D DCT, pHash, tile extraction. Written as plain math on arrays so every browser (and Node in tests) gets identical fingerprints.
- `core/fingerprint.ts`: turns pixels into the committed fingerprints.
- `core/localize.ts`: crop search by normalised cross-correlation, robust brightness/contrast fit, per-tile residuals, MAD thresholding, connected regions.
- `ml/embedder.ts`: MobileNetV2 graph model in TensorFlow.js (WebGL, CPU fallback). Reads the 1280-d average-pool layer and the ImageNet logits in one pass.
- `core/manifest.ts`, `core/ledger.ts`, `core/pipeline.ts`: the credential format, the two log back-ends, and the publish / verify flows with step-by-step traces.
- `ml/lab.ts`: the live robustness evaluation (10 transformations, ROC/AUC, top-1 retrieval, PCA).

**Transparency log (`backend/app/`)**: FastAPI, SQLite, NumPy. It never receives media. It verifies signatures and commitments, stores entries, signs tree heads, serves proofs, and runs cosine similarity search over stored embeddings. It also serves the built web app, so one process (or one container) is the whole product.

**Two interchangeable logs.** `ServerLedger` talks to the API. `BrowserLedger` implements the same interface in the tab (with its own log key) so the app also works on static hosting. On start the app probes `/api/v1/health` and picks one; the header shows which. Every answer from either is verified the same way, which is the point: clients do not trust the log, they check it.

## Trust boundaries

1. **The publisher's device** holds the only copy of the publisher's private key.
2. **The log** is untrusted for correctness: its outputs are signed and proven. It is trusted only for availability.
3. **The verifier's device** does all checking. Media never leaves it.

## Verification decision

```
exact SHA-256 match in log?           ── yes ─► check crypto ─► "Authentic original"
        │ no
nearest neighbour: cosine ≥ 0.80
or pHash distance ≤ 10 bits?          ── no ──► "No content credential found"
        │ yes
signature, commitments, STH, inclusion, consistency all valid?  ── no ─► "Credential failed verification"
        │ yes
align copy to signed thumbnail, compare 256 tiles
any region above threshold?           ── yes ─► "Modified copy of a signed original" + heat map
        │ no
"Authentic content, re-encoded" + list of global changes (resize, crop, recompression, brightness)
```

## Scaling notes

- Proof generation recomputes subtree hashes from the leaf list: O(n) per proof. Production logs store the tree's internal nodes (or use tiled logs, as Go's `sumdb` and Sigstore's Rekor v2 do) for O(log n).
- Similarity search is exact over an in-memory matrix. Beyond about a million entries use an approximate index (HNSW via pgvector or FAISS) and keep the exact check for the top candidates.
- SQLite is fine for a single writer. A shared deployment would move entries to PostgreSQL and serialise appends.
