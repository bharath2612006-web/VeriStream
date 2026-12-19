# Transparency log API

Base path `/api/v1`. JSON in and out. Interactive schema at `/docs` when the server runs.

| Method | Path | Body / query | Returns |
|---|---|---|---|
| GET | `/health` | | `{service: "veristream", entries, log_key}` |
| POST | `/entries` | `{manifest, signature, features}` | the stored record `{index, entry, manifest, features}` (201), or 400 with the reason |
| GET | `/entries` | `offset`, `limit` (≤ 200) | records in log order |
| GET | `/entries/{index}` | | one record |
| GET | `/entries/by-sha256/{hex}` | | `{record}` or `{record: null}` |
| POST | `/search` | `{embedding: base64 int8[1280], phash: 16 hex, k}` | `[{index, cosine, hamming}]`, best first |
| GET | `/log/sth` | | `{tree_size, root_hash, timestamp, log_key, signature}` |
| GET | `/log/proof/inclusion` | `index`, `tree_size` | `{proof: [hex…]}` |
| GET | `/log/proof/consistency` | `first`, `second` | `{proof: [hex…]}` |

**Submission checks** (`backend/app/log.py: check_submission`): manifest version and fields; Ed25519 signature over canonical JSON; embedding is exactly 1280 bytes and matches `fingerprints.embedding.sha256`; colour map is 3072 bytes and matches `color_sha256`; preview ≤ 256 KB and matches `preview_sha256`; thumbnail is 16384 bytes and its 256-tile Merkle root equals `fingerprints.tiles.root`; the same manifest cannot be logged twice.

**Log entry** (the bytes hashed into the leaf, canonical JSON):

```json
{ "v": 1, "manifest_sha256": "…", "signature": "<base64>", "key": "<publisher key hex>", "logged_at": 1766133000000 }
```

**STH signature** is Ed25519 over `canonical({log_key, root_hash, timestamp, tree_size})`.
