# VeriStream interview guide

How to present this project, and how to answer the deep follow-up questions. Read the "60-second pitch" until you can say it without notes, then work through the deep dives with the app open beside you.

## The 60-second pitch

> "Manipulated photos spread faster than corrections, and deepfake detectors don't generalise: we actually tried, and our EfficientNet classifier sat near 50% on held-out FaceForensics++ clips. So we flipped the problem. VeriStream lets a publisher sign an image when they release it, and lets anyone check a copy later, even after it has been compressed by WhatsApp, resized or cropped.
>
> It uses three layers. A **hard binding**: SHA-256 of the file inside an Ed25519-signed manifest. A **soft binding**: a MobileNetV2 embedding and a DCT perceptual hash, so we can still find the credential when the bytes have changed. And an **accountability layer**: an append-only Merkle transparency log, the same RFC 9162 design Certificate Transparency uses for HTTPS certificates, so the operator can't quietly edit or delete records. When a copy matches, we align it with the signed 128×128 tile map and show exactly which regions were edited.
>
> Everything runs in the browser, so images are never uploaded. The backend is FastAPI; the Python and TypeScript crypto are cross-tested byte for byte."

## The problem, in numbers you can quote carefully

- Detection vs provenance: detectors chase each new generator; provenance confirms what was published. The industry standard for provenance is **C2PA** (Coalition for Content Provenance and Authenticity: Adobe, Microsoft, BBC, Google, OpenAI, camera makers). Its spec separates **hard bindings** (cryptographic hashes) from **soft bindings** (watermarks and fingerprints) because hashes break on re-encoding. VeriStream implements that idea end to end.
- Social platforms strip metadata, so credentials embedded in the file (EXIF/XMP, C2PA JUMBF boxes) are often lost on upload. VeriStream's credentials live in a log and are found again from pixels, so stripping does not matter.

## Architecture, the two-minute version

Draw this on the whiteboard:

```
Publisher browser ──sign──► Transparency log ◄──search/prove── Verifier browser
  hash, pHash, tiles,         verify sig + commitments,          hash, pHash, embedding
  embedding, Ed25519          append Merkle leaf, sign head      check sig/proofs, align, diff
```

Key design decisions and why:

| Decision | Why | Trade-off |
|---|---|---|
| All media processing client-side | Privacy; server can't leak what it never sees; scales for free | Client needs a 14 MB model download; fingerprints must be deterministic across browsers (so we wrote our own resampler) |
| Ed25519 | Deterministic, 64-byte signatures, fast, no nonce pitfalls | No built-in certificate chain; identity needs a separate trust policy |
| RFC 9162 Merkle log | Anyone can audit; tampering is provable; proofs are O(log n) | Operator could still refuse service, or split views without witnesses |
| Commit to features by hash in the signed manifest | Server can store them without being trusted | Manifest format changes need a version bump |
| MobileNetV2 embedding | Robust to crops/rotations where pHash fails; small enough for a browser | Not trained for copy detection specifically; similar-looking different photos can score high, which is why crypto + tile checks decide the verdict |
| Two log back-ends behind one interface | Static demo hosting and a real server with the same client code | The in-browser log signs with a per-browser key; it is a demo, not a shared log |

## Deep dive: cryptography

**Q: Walk me through signing.**
The manifest (asset hash, fingerprints' hashes, caption, publisher public key) is serialised to canonical JSON: sorted keys, no whitespace, integers only. Ed25519 signs those bytes. Canonicalisation matters because a signature covers bytes; two semantically equal JSON objects can serialise differently, and Python and JavaScript must agree exactly. We test that with shared vectors.

**Q: How does Ed25519 work?**
Private key is a 32-byte seed; SHA-512 of it gives a scalar `a` and a nonce prefix. Public key `A = aB` on the Edwards curve. To sign: `r = H(prefix‖M)`, `R = rB`, `k = H(R‖A‖M)`, `S = r + ka mod L`. Verify `SB = R + kA`. The nonce is derived from the key and message, so it never repeats with different messages, which avoids the ECDSA nonce-reuse failure (Sony PS3). Security rests on the elliptic-curve discrete log problem, about 128-bit security.

**Q: Why a Merkle tree and not just a signed database?**
A signed row proves who wrote it, not that the database still contains it, or that it wasn't replaced. The Merkle root commits to every entry at once. Inclusion proofs show an entry is in the tree with about log₂(n) hashes; consistency proofs show a newer tree contains the older one unchanged. Clients keep signed tree heads, so if the operator rewrites history, the old signed head plus the failed proof is cryptographic evidence. Demo: *Transparency log → Try to cheat*.

**Q: Explain the 0x00 and 0x01 prefixes.**
Domain separation. Without them an attacker could take an inner node's two child hashes, present their concatenation as a "leaf", and get the same root: a second-preimage attack. Prefixing leaves and nodes differently makes those hash inputs disjoint.

**Q: Why split at the largest power of two?**
RFC 9162 builds left-balanced trees: the left subtree is always a perfect tree. Appending only ever adds on the right, so old subtrees keep their hashes, which is what makes compact consistency proofs possible. Bitcoin instead duplicates the last node on odd levels, which made two different transaction lists hash to the same root (CVE-2012-2459).

**Q: How does the consistency proof verify?**
The proof is the list of subtree roots needed to rebuild both the old root and the new root. The verifier walks bit by bit through `first-1` and `second-1`, combining proof hashes into two running roots; at the end both must equal the signed roots and the index must reach zero. (RFC 9162 §2.1.4.2; implemented in `frontend/src/core/merkle.ts` and `backend/app/merkle.py`, tested for every pair of sizes up to 33.)

**Q: What stops the operator showing different logs to different people?**
Nothing inside one client. That is the split-view attack. Defences: gossip (clients share signed heads), and witnesses that cosign each head after checking consistency. A client then accepts a head only with enough witness signatures. VeriStream's browser acts as a single witness; adding cosigning witnesses is the next step.

**Q: What does the server check on submission?**
Signature; that the stored embedding, colour map and preview hash to the values in the manifest; that the 256-tile Merkle root rebuilt from the thumbnail matches; sizes; no duplicates. So even the server can't swap features to steer search.

**Q: What can go wrong with keys?**
Key theft lets an attacker sign as the publisher. Mitigations: hardware keys (secure enclave, HSM, camera chips like Leica's), short-lived keys certified by a long-term key, and revocation entries in the log so verifiers reject signatures made after a revocation time. The demo keeps the key in localStorage, and says so.

## Deep dive: machine learning

**Q: Why not just compare hashes?**
SHA-256 has the avalanche property: one changed bit flips about half the output bits. Re-saving a JPEG changes many bits, so a cryptographic hash only matches identical files. On the AI model page, SHA-256 matches 0% of edited copies, pHash retrieves the right original for most but fails on mirrors (1 of 6) and crops (4 of 6), and the CNN retrieves 60 of 60.

**Q: What is a perceptual hash and where does it fail?**
Shrink to 32×32 grey, take the DCT, keep the 8×8 lowest frequencies, threshold at the median: 64 bits describing coarse structure. Survives compression and resizing. Fails on crops, rotations and mirroring, because those shift every frequency coefficient. The lab table shows this per transformation.

**Q: Why MobileNetV2, and what layer?**
It's accurate enough and small enough (about 3.5M parameters) to run in a browser at interactive speed. We take the 1280-d global-average-pool output before the classifier. Late convolutional features describe what is in the picture rather than exact pixels, so they're stable under the edits sharing causes. That's transfer learning: the network was trained for ImageNet classification, and its representation transfers to similarity search without fine-tuning.

**Q: Explain inverted residual blocks.**
Expand channels with 1×1 conv (×6), 3×3 depthwise conv per channel (cheap spatial filtering), linear 1×1 projection back down. The residual connects the thin bottlenecks. Depthwise separable convolution cuts compute about 8–9× versus a standard 3×3 convolution. The projection is linear because ReLU in a low-dimensional space destroys information.

**Q: Why cosine similarity? Why normalise?**
After L2 normalisation, cosine similarity is a dot product, and it ignores overall activation magnitude (which varies with contrast and brightness). It's also what ANN indexes optimise.

**Q: How did you pick the 0.65 threshold?**
From the score distributions in the lab. In one run, edited copies of the same image scored 0.60–1.0 (most above 0.85; mirrored and screenshot copies were lowest), while the highest score between two different images was 0.42. 0.65 sits in that gap, closer to the positives, and the pHash rule (≤ 10 bits) catches recompressed copies the CNN scores lower. It is a recall-leaning choice on purpose. A match is only a candidate: the signature and tile comparison then decide, so a false candidate becomes "modified", never "authentic". In production I'd calibrate on a large near-duplicate benchmark for a target false-match rate.

**Q: What are ROC and AUC?**
For every threshold, plot true-positive rate against false-positive rate. AUC is the probability that a random positive pair scores higher than a random negative pair. 0.5 is chance, 1.0 is perfect. It's threshold-independent, which is why it's the headline metric.

**Q: How do you avoid the model looking better than it is?**
The lab set is tiny (6 images, 66 variants) and we say so in the UI. It demonstrates relative behaviour (SHA vs pHash vs CNN), not production accuracy. A real evaluation needs thousands of distractor images, a held-out set, and harder edits. We also measured honestly in v1, when the deepfake classifier was at chance, and reported it.

**Q: How does tamper localization work?**
(1) If the aspect ratio changed, search crop boxes with normalised cross-correlation to find where the copy sits in the original. (2) Fit `copy ≈ gain·original + offset` robustly (refit after dropping the worst 25% of pixels) to cancel global brightness/contrast changes. (3) Per 8×8 tile, compute residual + gradient difference + excess chroma difference. (4) Flag tiles above median + 6×MAD: a robust outlier rule that adapts to how compressed the copy is. (5) Group flagged tiles into regions. The tiles compared against are Merkle-committed by the publisher's signature.

**Q: What is MAD and why not standard deviation?**
Median absolute deviation. The edited tiles are outliers; they inflate the mean and standard deviation and would raise the threshold enough to hide themselves. The median and MAD barely move when a minority of tiles are outliers (50% breakdown point).

**Q: Why did the original deepfake classifier fail?**
Small training subsets, one manipulation method, and the fundamental issue: classifiers learn generator- and compression-specific artefacts that don't transfer. Validation AUC was 0.50–0.55. Rather than claim results we didn't have, we pivoted to a problem ML solves reliably.

## Deep dive: engineering

- **Determinism.** Canvas resizing differs between browsers, which would change fingerprints. We decode once with the browser, then do all resampling with our own area-average resampler in plain TypeScript, so Chrome, Firefox, Safari and Node produce the same pHash and tiles.
- **Cross-language testing.** The TypeScript tests write Merkle, canonical JSON and Ed25519 vectors that the Python tests replay. The API tests submit credentials that the real browser pipeline produced (generated by running the app in headless Chromium).
- **Static hosting fallback.** The app probes the API; without it, a `BrowserLedger` implements the identical interface, so the hosted demo works with no server.
- **Security hygiene.** The server validates sizes and base64, never decodes media (so no image-parser attack surface server-side), keeps the log key with 0600 permissions, runs as a non-root user in Docker.
- **Complexity.** Inclusion proof O(log n) size; our server recomputes it in O(n) from leaves, fine for a demo. Production logs persist internal nodes or use tiled logs (Go checksum database, Sigstore Rekor v2). Search is O(n·d); HNSW gives roughly O(log n).

## Questions to expect, quick answers

- *Could someone screenshot and crop to evade?* The lab shows the CNN retrieved the right original for 100% of 75% crops and bordered screenshots in our run. A very tight crop of a small region would fall below threshold: that's a known limit.
- *What about AI-generated images?* An AI image has no credential, so it verifies as "no credential found". Generators that sign their outputs (C2PA from OpenAI, Adobe Firefly) could log them too, and the verdict would say who generated it.
- *Is the timestamp trustworthy?* The log assigns it and it's inside the signed leaf; ordering is fixed by the tree. A stronger design adds RFC 3161 timestamping or witness cosignatures.
- *Why not a blockchain?* We need append-only and publicly verifiable, not decentralised consensus. A Merkle log with witnesses gives the same tamper evidence at a fraction of the cost and complexity; this is the conclusion Certificate Transparency and Sigstore reached.
- *Why not watermarking?* Watermarks can be removed or forged, and they modify the image. They complement fingerprints (C2PA's "durable credentials" use both); a next step would be embedding the log index as a DCT-domain watermark.
- *GDPR / privacy?* No images are uploaded. The log holds a small preview and thumbnail by design; a privacy-sensitive deployment could drop the preview and keep only hashes and embeddings.

## What I'd build next

1. Witness cosigning and gossip of tree heads (split-view protection).
2. Video: sample frames, per-frame fingerprints in a Merkle tree, find which segments were cut or replaced.
3. Fine-tune the embedding with contrastive learning (SimCLR-style, positives = augmented copies) on a copy-detection dataset, then calibrate on DISC21.
4. ANN index (pgvector HNSW) and PostgreSQL for a multi-writer log.
5. Key certificates and revocation entries in the log.
6. A browser extension that verifies images in place on news sites and social feeds.

## Map of the code, for "show me where"

| Topic | File |
|---|---|
| RFC 9162 trees and proofs | `frontend/src/core/merkle.ts`, `backend/app/merkle.py` |
| Canonical JSON, SHA-256 | `frontend/src/core/bytes.ts`, `backend/app/crypto.py` |
| Ed25519 | `frontend/src/core/signing.ts`, `backend/app/crypto.py` |
| Manifest format and STH | `frontend/src/core/manifest.ts` |
| pHash, DCT, resampling | `frontend/src/core/imaging.ts` |
| CNN embedding | `frontend/src/ml/embedder.ts` |
| Tamper localization | `frontend/src/core/localize.ts` |
| Publish and verify flows | `frontend/src/core/pipeline.ts` |
| Log server | `backend/app/log.py`, `backend/app/main.py` |
| Evaluation (ROC, PCA) | `frontend/src/ml/lab.ts` |

## C2PA and the image library

**What is it?** C2PA Content Credentials are signed manifests stored inside an image file. The Check page validates them, and the Library shows real ones from news publishers.

**Why have both C2PA and your own log?** C2PA proves who signed one exact file. Most sharing apps strip or break it when they re-save the photo. VeriStream's fingerprints and log can still recognise that copy, and show which area changed.

**How do you know the signer is really CBC?** A valid signature only proves that some key signed the file. The certificate also has to be on a trust list. VeriStream checks the IPTC Verified News Publishers List first, then the C2PA Trust List. If neither has it, the app says "signer not confirmed" even though the signature is valid.

**Is there an API for all verified images?** No. News publishers do not share one public feed of signed images. The library uses the samples that publishers gave to IPTC, plus key-free search APIs from public archives. Archive images are labelled as coming from the source, not as signed.

**What does it still not prove?** That the caption is true or the scene was not staged. It proves origin and integrity.
