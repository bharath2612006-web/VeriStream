# Cryptography

VeriStream uses three primitives (SHA-256, Ed25519, Merkle trees) and composes them into two structures: a **signed manifest** per image and an **append-only transparency log** over all manifests. All primitives come from audited libraries (`@noble/hashes`, `@noble/ed25519` in the browser; OpenSSL via `pyca/cryptography` on the server). Nothing is home-rolled except the Merkle tree logic, which follows RFC 9162 line by line and is tested exhaustively.

## 1. SHA-256 (FIPS 180-4)

A cryptographic hash maps any input to 256 bits such that it is infeasible to find two inputs with the same output (collision resistance, ~2^128 work by the birthday bound) or an input for a given output (preimage resistance, ~2^256).

Where it is used:

| Use | Input | Purpose |
|---|---|---|
| Hard binding | the exact file bytes | proves a copy is bit-for-bit the original |
| Commitments | embedding bytes, colour thumbnail, preview JPEG | lets the signature cover large data without containing it |
| Merkle leaves and nodes | `0x00 ‖ data`, `0x01 ‖ left ‖ right` | builds the tile tree and the log tree |
| Key IDs | raw 32-byte public key | short, stable identifier |

The **avalanche effect** (one changed input bit flips about half the output bits) is exactly why a hash alone cannot recognise a re-saved photo, and why VeriStream adds learned fingerprints. The *How it works* page demonstrates this live.

## 2. Ed25519 signatures (RFC 8032)

Ed25519 is a Schnorr-style signature scheme on the twisted Edwards curve birationally equivalent to Curve25519.

- Private key: a 32-byte seed. It is hashed with SHA-512; the first half (clamped) is the scalar `a`, the second half is a nonce prefix.
- Public key: the point `A = a·B` (B is the base point), compressed to 32 bytes.
- Sign message M: `r = SHA-512(prefix ‖ M) mod L`, `R = r·B`, `k = SHA-512(R ‖ A ‖ M) mod L`, `S = r + k·a mod L`. Signature = `R ‖ S` (64 bytes).
- Verify: check `S·B = R + k·A`.

Why Ed25519 rather than ECDSA or RSA: deterministic nonces (no catastrophic nonce-reuse bug like the PlayStation 3 ECDSA break), small keys and signatures (32 / 64 bytes), fast, constant-time implementations, ~128-bit security. Breaking it means solving the elliptic-curve discrete log problem.

**Who signs what**

- The **publisher** signs the manifest in their browser. The private key never leaves the device. The server only ever sees the public key.
- The **log operator** signs each tree head (STH) with its own key, so clients can hold the operator to what it published.

## 3. Canonical JSON

A signature covers bytes, not "a JSON object". `{"a":1,"b":2}` and `{"b":2,"a":1}` are the same object but different bytes. Both sides therefore serialise manifests canonically: keys sorted, no whitespace, integers only (floats are rejected because their text form is ambiguous across languages), UTF-8. This matches RFC 8785 (JCS) for the value types used. TypeScript `canonicalize()` and Python `canonical()` are tested to produce identical bytes on shared vectors.

## 4. The manifest (content credential)

```json
{
  "v": 1, "type": "veristream/manifest",
  "asset": { "sha256": "…", "mime": "image/jpeg", "bytes": 81556, "width": 512, "height": 512, "name": "astronaut.jpg" },
  "fingerprints": {
    "phash": "c3a1…",                                         // 64-bit DCT perceptual hash
    "embedding": { "model": "MobileNetV2 …", "dim": 1280, "sha256": "…" },
    "tiles": { "grid": 16, "thumb": 128, "root": "…" },        // Merkle root over 256 tiles
    "color_sha256": "…", "preview_sha256": "…"
  },
  "claim": { "title": "…", "caption": "…", "creator": "…", "source": "…", "created_at": "2026-…Z" },
  "publisher": { "name": "…", "key": "<hex Ed25519 public key>" }
}
```

The signature is `Ed25519(canonical(manifest))`. Because the manifest commits to the SHA-256 of every feature, the server can store features next to the manifest, and any verifier can detect if a stored feature was swapped (the API tests do exactly this).

**Tile commitments.** The 128×128 grey thumbnail is split into 16×16 tiles of 8×8 pixels. Each tile, prefixed with its row and column, becomes a Merkle leaf, and the root goes into the manifest. A verifier can check one tile with a log₂(256) = 8-hash proof, and the tamper map compares the suspect copy against tiles that are provably the signed ones.

## 5. RFC 9162 Merkle trees

Certificate Transparency (RFC 6962, updated by RFC 9162) is how browsers make sure no certificate authority can secretly issue a certificate for your domain. VeriStream applies the same structure to media credentials.

**Hashing with domain separation**

```
leaf  = SHA-256(0x00 ‖ entry)
node  = SHA-256(0x01 ‖ left ‖ right)
MTH([])        = SHA-256("")
MTH([d])       = leaf(d)
MTH(D[0:n])    = node(MTH(D[0:k]), MTH(D[k:n]))   where k = largest power of two < n
```

The `0x00`/`0x01` prefixes prevent a second-preimage attack where an attacker presents an inner node's two children as if they were a leaf. Splitting at the largest power of two makes the tree **left-balanced**, so appending never moves existing subtrees: a property consistency proofs depend on. (Bitcoin's Merkle tree duplicates the last node instead, which famously enabled CVE-2012-2459.)

**Inclusion proof (audit path).** To prove entry *m* is in a tree of size *n*, the log returns the sibling hashes along the path from the leaf to the root, about log₂(n) of them. The verifier hashes upward (RFC 9162 §2.1.3.2) and compares with the signed root. 30 hashes suffice for a billion entries.

**Consistency proof.** To prove the tree of size *m* is a prefix of the tree of size *n* (nothing was edited, removed or reordered, only appended), the log returns the minimal set of subtree roots from which both the old and the new root can be recomputed (§2.1.4). The verifier algorithm walks both roots simultaneously from the same proof.

**Signed tree head (STH).** `{tree_size, root_hash, timestamp, log_key}` signed by the log key. An STH is a commitment: if the operator later shows anyone a tree that is not consistent with it, the two signed heads together are cryptographic proof of misbehaviour.

**Witnessing.** The browser stores the last STH it verified. Every later visit requests a consistency proof from that size to the current size. If the operator rewrote history, verification fails. The *How it works > Public log* page lets you run this attack against the local log and watch it fail. Production systems add independent witnesses that co-sign heads and gossip them, so a log cannot show different histories to different users (a split view).

## 6. Threat model

| Adversary | Attack | Defence |
|---|---|---|
| Image manipulator | Edits a signed photo and reshares it | Soft binding finds the original; signed tiles localise the edit; verdict "modified" |
| Forger | Creates a credential for a fake photo under a newsroom's name | Cannot produce a valid Ed25519 signature for that newsroom's key |
| Thief | Signs someone else's photo with their own key | The log timestamps and orders entries; the earlier credential is public evidence |
| Log operator | Deletes, edits or back-dates an entry | Consistency proofs against stored STHs fail; signed STHs are evidence |
| Log operator | Shows different users different logs | Witnesses / gossip of STHs (described; single-witness in the demo) |
| Storage attacker | Swaps a stored embedding or thumbnail to steer matches | Features are committed in the signed manifest; mismatch is rejected |
| Network attacker | Tampers with API responses | Every answer is verified client-side against signatures and proofs |
| Platform | Strips metadata | Nothing is embedded; matching works from pixels |

Out of scope: a compromised publisher key (mitigation: hardware keys, key revocation entries in the log), a publisher who signs a staged scene (provenance proves origin, not truth), and adversarial ML examples crafted to collide embeddings (mitigation: the signature and tile check run after the match, so a collision yields "modified", not "authentic").
