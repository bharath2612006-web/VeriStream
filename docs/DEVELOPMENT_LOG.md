# Development log

The platform branch introduces the first runnable media-to-certificate workflow. Synthetic inputs exercise signing, tamper detection, chunk replay, decoded-frame hashing, and production-mode inference behavior. The browser suite follows a real login, upload, certificate download and public verification round trip. Deployment and test commands live in COMMANDS.md.

The Compose stack passed a loopback smoke check through NGINX using PostgreSQL, MinIO and the Redis-backed worker. Grafana reported a healthy database and PostgreSQL reported pgvector 0.8.7. The demo frame inspector includes a separately signed, browser-verifiable synthetic frame tree.
