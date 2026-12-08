# Database schema

The initial SQLAlchemy schema is created on startup. Jobs use an opaque random primary key and store filename, timestamp, processing state, certificate, byte-block leaf list and worker result. Sessions store a SHA-256 digest of an opaque bearer token and an expiry time. Audit events use an integer sequence, timestamp, action and optional job identifier.

Media bytes live outside the database under the job identifier. PostgreSQL initialization enables pgvector. Embedding dimensions, model versions and similarity thresholds depend on the agreed inference schema.

The schema_migrations table records the initial baseline. Startup takes a database transaction lock before applying the baseline and refuses a database from a newer schema version.
