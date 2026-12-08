# VeriStream — AGENTS.md

## Project Overview

VeriStream is a cryptographic deepfake detection and media provenance firewall that combines multimodal AI, cryptographic verification, full-stack engineering and cloud infrastructure.

## Team Ownership

### Bharath — System and Platform Engineering

Owned directories:
- frontend/
- backend/
- cryptography/
- infrastructure/
- .github/

Responsibilities: React frontend, FastAPI backend, PostgreSQL, pgvector, MinIO, Redis orchestration, SHA-256, Merkle trees, Ed25519, authentication, networking, CI/CD, monitoring and deployment.

### Akarsh — AI and Deep Learning Engineering

Owned directory:
- ml_engine/

Responsibilities: dataset preparation, preprocessing, video detection, audio detection, model training, multimodal fusion, perceptual embeddings, explainability, inference workers, GPU containers and model evaluation.

## Shared Components

- contracts/
- docs/
- tests/integration/
- AGENTS.md
- README.md

Changes to shared contracts require agreement from both developers.

## Mandatory Development Rules

1. Never modify files owned by the other developer without explicit approval.
2. Always work on a dedicated feature branch.
3. Never push directly to main.
4. Follow the shared API and inference schemas.
5. Do not introduce breaking contract changes without coordination.
6. Never commit secrets, private keys, datasets, model checkpoints or uploaded media.
7. Do not replace existing architecture without approval.
8. Write tests for every major feature.
9. Update documentation after completing a module.
10. Do not fabricate model predictions, evaluation metrics or security guarantees.
11. Clearly distinguish mock results from actual inference results.
12. Maintain independently executable services.
13. Use environment variables for configuration.
14. Report modified files, test results, dependencies and known limitations after each task.

## Integration Rules

The backend submits inference jobs through the agreed queue interface. The ML worker processes media and returns standardized JSON results.

The ML worker must not directly modify application database tables or frontend files.

The backend must not modify model training logic or inference internals.

The shared contract is the source of truth for communication between services.

## Security Rules

Treat uploaded media as untrusted input. Validate file types and sizes, isolate media processing and apply resource limits.

Use established cryptography libraries. Protect private signing keys and never expose them through public APIs.

A signed provenance certificate establishes integrity of signed content and recorded processing events, not absolute proof of authenticity.
