# VeriStream v1 preview integration proposal

**For review by Bharath and Akarsh.** The [HTTP contract](preview.openapi.json)
describes the running synchronous ML preview. The [queue request](job-request.schema.json)
and [queue result](job-response.schema.json) are proposed messages. The ML adapter
implements them using Redis Streams and S3-compatible storage. Backend integration
and joint contract approval are pending. Promote agreed schemas into `contracts/` after review.

### Backend to ML

1. The backend validates the upload, stores the object, assigns a stable job ID and publishes the request below. The bucket and key must identify an object authorized for that job.
2. The worker retrieves the object and posts its raw bytes to the local preview at `POST /analyze` with `Content-Type: video/mp4`. The preview currently listens on loopback. Use `http://127.0.0.1:8766` for the local demo.
3. The adapter validates the HTTP response, wraps it in the result envelope and returns it through the agreed queue interface. Copy both IDs from the original request; use the job ID to deduplicate redeliveries. The backend owns application state.

Example queue request (illustrative storage IDs):

```json
{
  "schema_version": "1.0-preview",
  "job_id": "preview-check-012",
  "media_id": "ffpp-012",
  "media_type": "video",
  "storage_bucket": "uploads",
  "object_key": "ffpp/012.mp4",
  "analysis_options": {
    "video_detection": true,
    "audio_detection": false,
    "generate_heatmaps": false,
    "generate_embeddings": false
  }
}
```

Example proposed result envelope. The inner result is the actual HTTP response
from the original FaceForensics++ c23 clip `012.mp4`. The outer IDs are illustrative.

```json
{
  "schema_version": "1.0-preview",
  "job_id": "preview-check-012",
  "media_id": "ffpp-012",
  "result": {
    "status": "completed",
    "model_version": "efficientnet-b0-320-v1-preview",
    "is_mock": false,
    "assessment": "experimental_video_score",
    "prediction": null,
    "video_fake_score": 0.5388802289962769,
    "combined_fake_score": 0.5388802289962769,
    "audio_fake_score": null,
    "audio_status": "no_track"
  }
}
```

### Errors and UI behavior

The HTTP contract maps 408, 413, 415, 422 and 429 to their exact JSON error codes.
For example, unreadable media returns HTTP 422 with this body:

```json
{"status":"failed","error":{"code":"video_unreadable"},"prediction":null,"video_fake_score":null,"combined_fake_score":null,"audio_fake_score":null}
```

Treat 413, 415 and 422 as terminal for the submitted input. For transient timeouts,
unavailability or a busy worker, use bounded retries before publishing a final
failure. The proposal reserves `media_unavailable` for retrieval failure and
`preview_unavailable` for unavailable/invalid upstream responses. Return null
scores for failures. Agree on queue transport, retry budget and result delivery
before enabling the adapter.

Label the successful value **Experimental video score**. Display the score once:
the combined and video fields must be equal in v1; the adapter should check
equality since JSON Schema cannot express that invariant. Keep the verdict unset.
For `no_track`, display “No audio track found”. For `present_unanalyzed`, display
“Audio track present; audio analysis unavailable in v1”. The score is uncalibrated.
The evaluated checkpoint achieved 50% accuracy on 20 local test clips.

### Connecting the backend

Use standalone Redis 6.2+ with persistence appropriate for the deployment.
Run `python -m pip install -r ml_engine/requirements-worker.txt` and then
`python ml_engine/queue_worker.py` from the repository root. The preview service
must already be running. The worker needs these environment variables:

| Variable | Purpose |
|---|---|
| `VERISTREAM_REDIS_URL` | Redis connection URL |
| `VERISTREAM_S3_ENDPOINT` | MinIO or S3-compatible endpoint URL |
| `VERISTREAM_BUCKET` | Only bucket this worker may read, such as `uploads` |
| `VERISTREAM_PREVIEW_URL` | Defaults to `http://127.0.0.1:8766/analyze` |
| `VERISTREAM_QUEUE_PREFIX` | Defaults to `veristream:v1` |

Supply read-only bucket credentials via boto3's normal credential chain.
Each request should refer to an immutable object for the duration of the job.
Only trusted backend publishers should be granted write access to the jobs stream.

With the default prefix, publish with
`redis_client.xadd("veristream:v1:jobs", {"payload": json.dumps(request)})`.
The ML group `ml-preview-v1` reads from the beginning and recovers unacknowledged
entries after five idle minutes. The worker makes up to three attempts on transient
failures with one- and two-second delays. An oversized object or missing authorized
object yields a terminal failed result.

Create a separate backend consumer group on `veristream:v1:results` starting at
`0-0`; use `XREADGROUP` to read the JSON `payload`. Validate it, correlate both
IDs, persist the result idempotently, then `XACK`. The backend owns recovery of
its pending result entries. Result publication, deduplication marker creation,
and input acknowledgment are committed in one Redis transaction. A crash can
repeat inference, but an identical job produces a single result while its marker
is retained. Do not trim unprocessed streams or expire deduplication markers
before the backend's replay window. The adapter applies no automatic retention.

Schema-invalid messages and conflicting reuse of a job ID go to
`veristream:v1:invalid` with `source_id` and `reason`. Use a fresh job ID to
intentionally rerun a completed or terminally failed job.

For the optional integration test, install `fakeredis` and `moto[s3]`, point
`VERISTREAM_SMOKE_REDIS_URL` at an isolated Redis and `VERISTREAM_SMOKE_CLIP`
at the original c23 `012.mp4`, and run
`python -m unittest discover -s ml_engine -p test_queue_live.py -v`.
The test uses a unique stream prefix, an in-memory S3 fixture, and the live preview.
