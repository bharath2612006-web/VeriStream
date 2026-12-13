# Integration status

Implemented platform paths include analyst sessions, bounded and chunked media ingestion, durable catalog and object storage adapters, a demo worker, raw-file and decoded-frame provenance, public verification, audit search, monitoring and local deployment configuration.

The platform backend now publishes MP4 jobs and consumes results using the existing v1 preview draft schemas; the ML-owned adapter remains unchanged. The integration is optional through `ML_QUEUE_ENABLED` and Compose profile `ml`. Real scores still require the approved preview checkpoint and running preview service. Audio inference, verdicts, heatmaps, suspicious timestamps, learned similarity matches, confidence and GPU utilization remain unavailable until the ML service supplies those measurements.

Operational work before a public deployment includes per-user identity, tenant isolation, load and recovery testing, retention enforcement and cloud provisioning. Local-demo frame certificates cover the first 301 decoded frames.
