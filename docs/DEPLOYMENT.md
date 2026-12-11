# Deployment

Compose runs the web gateway on 127.0.0.1:8080 and Grafana on 127.0.0.1:3000. Configure ANALYST_PASSWORD, POSTGRES_PASSWORD, MINIO_PASSWORD and GRAFANA_PASSWORD in a private local .env. Generate independent high-entropy values; use URL-safe characters for the PostgreSQL password. Run docker compose up -d --build. Sign in to Grafana with admin and the configured Grafana password.

PostgreSQL, Redis, MinIO and Prometheus stay on the internal Compose network. Persistent database, original media and signing state use named volumes. Back up and restore all three together. The Grafana dashboard queries actual Prometheus HTTP counters and latency histograms.

The supplied stack uses demo inference. AWS deployment requires an approved account, region, access policy, TLS endpoint, storage retention and budget. Use private database and object-storage connectivity, a managed signing-secret mount and workload-specific IAM. Validate restores, decoder isolation and key rotation before handling external media.

The Compose MinIO image builds from the pinned upstream release because a registry may restrict prebuilt images. The initial build requires access to GitHub, Go dependencies and base-image registries.

infrastructure/aws-private-host.yaml defines a private EC2 evaluation host using an existing subnet, an encrypted disk, IMDSv2 and Session Manager access. It installs Docker. Installing the Compose plugin, distributing the private source or built images, configuring secrets and launching the stack are separate operator steps. No cloud resources are created by the local build or tests.
