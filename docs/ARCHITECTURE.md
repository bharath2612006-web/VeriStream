# Platform architecture

React talks to versioned FastAPI endpoints through the same origin. NGINX serves the production bundle and applies separate admission limits to login, verification and ingestion. The API signs ingestion manifests with Ed25519. The worker computes frame certificates for supported videos. A signature binds the record to a signing key. A trust decision about the media's origin requires a policy for that key.

In Compose, PostgreSQL stores workflow state, Redis holds pending identifiers, and MinIO stores original bytes. The platform worker reconciles pending jobs from PostgreSQL and processes them idempotently at the status transition. Local development uses SQLite, disk storage and FastAPI background tasks. The local executor is intended for a single process.

The platform demo worker returns an explicit inconclusive mock response. The standalone visual workbench has its own synthetic fixture. Production returns an unavailable inference status until the team approves the external worker interface. No changes are required in the ML-owned directory to run this platform.
