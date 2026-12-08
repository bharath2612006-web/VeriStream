# Security and trust

The local workspace has a public verifier and one password-authenticated analyst role. Use an independently generated password and restrict local access. Production session cookies require HTTPS. Browser cookies are HTTP-only and SameSite Strict. Deploy behind TLS before using remote credentials or private media.

Ingress caps request bodies and rate-limits sensitive routes. The platform checks container signatures and file size. Treat all media bytes and file names as untrusted. The video decoder uses a fixed demuxer, restricted protocols, a timeout, one thread and a bounded output. Apply container CPU, memory and network isolation for hostile uploads. Keep the decoder patched.

Use SIGNING_KEY_FILE to mount a 32-byte raw Ed25519 private key outside the repository. For local development a private key is generated once with owner-only permissions. Back up signing material separately. To rotate, retain the old base64 public key under trusted in a TRUST_REGISTRY JSON file, mount the new private key, and restart the signers. Revoke a key by adding its SHA-256 public-key fingerprint to revoked. The verifier reloads the registry on each request.

Signed records attest to the bytes and processing metadata observed during ingestion. Key trust, original capture provenance, and ML inference are independent judgments. Uploaded media and credentials belong in excluded private storage.

Optionally set REVIEWER_PASSWORD to a separate secret of at least twelve characters. Reviewers can read reports, audit history and operational status. Only analysts can submit media and finalize uploads.
