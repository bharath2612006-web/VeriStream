## Phase 2.4 video service handoff

This service runs separately from the v2 image credentials app. The legacy video UI and Vite proxy are only available on codex/phase24-preview. No v2 backend route or queue schema change is included. Keep video uploads opt-in and separate from image verification.

Use Python 3.11+ with torch, torchvision, PyAV (av), opencv-python-headless, FastAPI and uvicorn. Obtain phase22-selected.pt and yunet.onnx privately from Akarsh. The service checks both against the SHA-256 values in v1_preview.py. Set VERISTREAM_CHECKPOINT and VERISTREAM_YUNET to absolute file paths, or place both in artifacts/ffpp outside version control. Run from the repository root.

```sh
python ml_engine/v1_preview.py
curl -i -H "Content-Type: video/mp4" --data-binary @sample.mp4 http://127.0.0.1:8766/analyze
```

Send raw bytes to POST /analyze on loopback. The existing v1 JSON envelope returns video_fake_score, the same combined_fake_score, null prediction and audio_fake_score, and audio_status. A 422 video_unreadable response has null scores. See contracts_draft/README.md for the Redis adapter. The X-VeriStream-Checkpoint response header identifies phase22-epoch3. The legacy model_version field alone cannot identify this revision. Preserve the revision when designing backend storage. The existing queue envelope does not carry it. Coordinate contract changes before using a revision-specific cutoff in stored reports.

### Local web preview

With the preview running on port 8766, open the Vite development app at
`/#engine`. For demo records the browser retrieves the original MP4 and posts
it via the local Vite proxy. The page displays a temporary video-only label
at threshold 0.5. No result is written to the catalog. Production uses the
queue. A replacement preview must preserve the HTTP response fields and
revalidate its threshold before the label is used.

# Video dataset preparation

From the repository root, run `python ml_engine/ff_manifest.py DATASET_ROOT SPLITS_DIR` to print a CSV index. Use the original YouTube and Deepfakes c23 video directories from FaceForensics++ and its official [train, val, and test split files](https://github.com/ondyari/FaceForensics/tree/master/dataset/splits). Keep the dataset outside Git.

The index preserves both source IDs from manipulated filenames and checks that both belong to the same official split. It accepts partial downloads. Indexing checks filenames and split membership only. Media decoding and class counts per split must be checked before training.

Run `python -m unittest discover -s ml_engine -p test_ff_manifest.py` for the synthetic manifest tests. Python's standard library is sufficient.

## Local training smoke test

With PyAV, Pillow, PyTorch and torchvision installed, run
`python ml_engine/video_smoke.py DATASET_ROOT SPLITS_DIR artifacts/ffpp/smoke`
on a small trusted c23 subset. The script decodes every clip, records counts in
`decode.csv`, and samples four evenly spaced frames. A randomly initialized
EfficientNet-B0 takes one optimization step per official training clip, then
checks that the reloaded checkpoint reproduces its logits. The smoke checkpoint
exercises the training pipeline only. Use a larger split and a separate evaluation
run before interpreting any model scores.

With the video dependencies available, run `python -m unittest discover -s ml_engine`
to check both the manifest and the frame sampling logic.

## Fine-tuned video pilot

Run `python ml_engine/video_baseline.py DATASET_ROOT SPLITS_DIR NEW_OUTPUT_DIR`
with the same dependencies. The first run also needs torchvision's official
EfficientNet-B0 ImageNet weights. Use an ignored output path under `artifacts/`.
The pilot holds four 160×160 RGB frames per clip in RAM and is intended for small
subsets. It uses ImageNet normalization, seed 42, clip-level cross-entropy,
and AdamW at 0.0001 with two clips per batch. The final two feature stages
and classifier are trainable. Batch-normalization statistics remain fixed.
The lowest validation loss across three epochs selects the checkpoint before
test evaluation. The decision threshold is fixed at 0.5.

The output contains the selected weights, per-clip validation and test scores,
and split counts, ROC-AUC, accuracy and confusion counts in `metrics.json`.
The subset covers one manipulation method and compression level.

## Face-crop comparison

Install `opencv-python-headless` for this experiment and its tests. Add
`--face-crop PATH_TO_YUNET_ONNX --validation-only` to the pilot command and choose a new output
directory. Use the [OpenCV Zoo YuNet 2023mar weights](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet).
On each of the same four frames, YuNet (score threshold 0.8)
selects the largest detected face. A square crop with a 40% margin is resized to
160×160. If detection fails, the original frame goes through the full-frame
preprocessing path. The metrics file records detection coverage by split.
Validation-only mode skips test clips before decoding. Compare validation
metrics with the full-frame run on the identical subset.

## Expanded local training

For a full-frame comparison with an earlier pilot, supply its checkpoint and
original file manifest. From the repository root:

```text
python ml_engine/video_baseline.py DATASET_ROOT SPLITS_DIR NEW_OUTPUT_DIR --validation-only --comparison PREVIOUS_BASELINE_PT --previous-files PREVIOUS_PILOT_FILES_TXT --manifest EXPANDED_FILES_TXT --epochs 6 --matched
```

The expanded experiment pairs each original training clip with its corresponding
edit in one batch. It adds half the logistic ranking loss on their manipulation
logits to classification cross-entropy. Inference still processes one clip at a
time. The lowest loss on the previous validation clips selects the epoch.
New official validation pairs are scored after checkpoint selection, alongside
the original checkpoint at the same fixed 0.5 threshold. The per-clip CSV and
JSON report include both models. This measures the combined effect of more
training footage, matched training, and the longer schedule.

## Native-resolution detail experiment

Run `python ml_engine/detail_pilot.py DATASET_ROOT SPLITS_DIR FRESH_VAL_TXT ORIGINAL_FULL_FRAME_PT NEW_OUTPUT_DIR`
with the local video dependencies. Each line of the fresh manifest is a relative
path from the official validation split. Use source pairs unseen in earlier
comparisons. The script fits a regularized logistic model on the official
training clips present locally. Four full-resolution grayscale frames yield
histograms of local pixel differences over nine regions. The fitted detail
score is added to the original full-frame model's manipulation log odds.
The output contains the detail weights, normalization parameters, paired
scores, and metrics at the fixed 0.5 threshold. Pair the detail weights with
the same full-frame checkpoint used for the run. These features can respond
to encoding differences, so a change in compression requires separate evaluation.

### Local results

Both experiments used 192 balanced training clips from 48 official source pairs.
The matched EfficientNet selected epoch 1 of 6 on the initial 16 validation clips.
On 48 additional validation clips it scored 50.0% accuracy and 0.533 ROC-AUC.
The original checkpoint scored 54.2% and 0.497 on those same clips.

The separate detail experiment used the original EfficientNet checkpoint with
a fitted texture score. On a fresh 48-clip validation cohort the combination
scored 50.0% accuracy and 0.547 ROC-AUC, versus 47.9% and 0.503 for the original
checkpoint alone. Both detected 5 of 24 manipulations. Each comparison cohort
contained 12 source pairs. Neither experiment evaluated the official test set.

## Resizing audit on matched training clips

Run `python ml_engine/resize_audit.py DATASET_ROOT SPLITS_DIR YUNET_ONNX NEW_OUTPUT_DIR`.
For each training edit, the script pairs the target original and uses the pilot's
four frame indices. Frame counts, dimensions and presentation times must align.
The same padded face box from the original is mapped onto both images at native
resolution, 160×160 and 320×320. The CSV contains mean absolute RGB differences
inside and outside this box (0–255 intensity units). The summary gives medians
of per-frame values and resized/native ratios, excluding zero denominators.
Source and edited video encodings both contribute to the measured difference.

Across 96 local c23 training edits, 378 of 384 sampled frame pairs passed the
alignment checks. Median per-frame face-region difference retention was 80.6%
at 160×160 and 89.7% at 320×320. Outside the face box it was 52.6% and 69.8%.
These measurements motivated the controlled resolution comparison below.

## Final local resolution comparison and AMD training

The controlled runs use all locally available official training and validation
clips, four full frames, seed 42, three epochs and the regular classification
loss. Set `--validation-only --image-size 160` or `--validation-only --image-size 320`.
Each candidate starts from ImageNet weights. Select the lowest validation loss
across runs and epochs, breaking ties in favor of the smaller input. Evaluate
only the selected checkpoint on the local official test subset:

```text
python ml_engine/evaluate_resolution.py DATASET_ROOT SPLITS_DIR NEW_TEST_OUTPUT RUN_160 RUN_320
```

On the AMD VM, use a ROCm PyTorch environment with matching torchvision,
PyAV and Pillow. Provide the approved FaceForensics++ c23 original and
Deepfakes directories, the official split JSONs and the local test output's
`metrics.json`. Place model output on persistent storage. From the project root:

```text
python ml_engine/train_amd.py DATASET_ROOT SPLITS_DIR NEW_CLOUD_OUTPUT LOCAL_METRICS_JSON --epochs 3
```

The cloud entry point checks for a visible ROCm GPU and complete official
training and validation clip lists, then trains from ImageNet weights at the
selected resolution. It saves the validation-selected checkpoint, metrics and
per-clip validation scores. RAM use for sampled frames is approximately
1.2 MB per clip at 320×320. `TORCH_HOME` can point to a persistent cache.

On 192 local training and 112 validation clips, the 160×160 candidate reached
49.1% validation accuracy and 0.520 ROC-AUC. The 320×320 candidate reached 52.7%
and 0.549. Its third epoch had the lowest validation loss (0.69173). On the
20-clip local test subset it detected 9 of 10 edits and flagged 9 of 10 originals
at 0.5, giving 50.0% accuracy and 0.580 ROC-AUC. This is a research baseline.

## v1 local video scoring preview

From the repository root in the current Windows environment:

```powershell
$env:VERISTREAM_CHECKPOINT = (Resolve-Path artifacts/ffpp/resolution-320/baseline.pt).Path
$env:PYTHONPATH = ((Resolve-Path artifacts/ffpp/preview-deps).Path, (Resolve-Path artifacts/ffpp/python).Path -join ';')
$env:VERISTREAM_PORT = '8766'
python ml_engine/v1_preview.py
```

Open `http://127.0.0.1:8766/docs`, expand **POST /analyze**, select **Try it out**,
choose a local H.264 MP4, and select **Execute**. The API accepts raw MP4 bytes:

```powershell
curl.exe --header "Content-Type: video/mp4" --data-binary "@sample.mp4" http://127.0.0.1:8766/analyze
```

Tested with FastAPI 0.166.0, Uvicorn 0.56.0, PyAV 19.0.2 and the existing
torch/torchvision installation. The service checks the checkpoint hash and loads
the network once. Each temporary upload is decoded in a separate process with
a 30-second timeout. Four frames are scored in one batch. Limits are 32 MiB,
one H.264 video stream, 2,073,600 pixels per frame and 4–1,800 frames.
This loopback demo needs deployment isolation before accepting public uploads.

Successful responses include a real experimental score, a video-only combined
score, and a null verdict. Audio status distinguishes no track from an unanalyzed
track. Decode errors return HTTP 422 with null scores. The preview API is local
to the ML service; integration with the platform requires the shared contract.

The [ML queue adapter handoff](contracts_draft/README.md#connecting-the-backend)
documents standalone startup, MinIO credentials, Redis Streams names and
delivery semantics, and the live sample test.

Over 20 existing test uploads, median end-to-end time was 0.90 seconds and all
scores matched the saved evaluation predictions. A threshold chosen to maximize
validation accuracy (ties favor fewer false positives, then proximity to 0.5)
was 0.52585. At that threshold the same test clips yielded 2 false positives
and 2 detected edits, still 50% accuracy.

## Phase 2.4 local web preview

From the repo root run `python ml_engine/v1_preview.py` with torch, torchvision, PyAV, opencv-python-headless, FastAPI and uvicorn installed. The default port is 8766. The default files are artifacts/ffpp/phase22-selected.pt (Kaggle Phase 2.2 Version 2 selected.pt) and artifacts/ffpp/yunet.onnx. Override via VERISTREAM_CHECKPOINT and VERISTREAM_YUNET. Both hashes are checked on startup. Unset any Phase 1 override before trying the new default. Explicit legacy checkpoint settings keep their four-frame path.

Run the standard backend and Vite dev server. Open /#engine after signing in. For demo records the browser sends the original through /local-preview. The phase22-epoch3 revision selects the experimental 0.48 cutoff. The signed demo report and the v1 queue schema are unchanged. Persisted queue results lack revision metadata and retain their legacy 0.5 display cutoff. Do not use these for Phase 2.4 decisions until the contract is coordinated.

The Phase 2.2 decoder requires 8 to 1800 frames in a single H.264 MP4 video stream, up to 32 MiB and 2073600 pixels/frame. It samples eight evenly spaced frames and applies YuNet face cropping with full-frame fallback, then averages logits before softmax. The four web thumbnails are independent. Audio presence only. Scores are uncalibrated. Phase 2.3 test results at 0.48 were 623/700 correct, 29/140 false positives and 48/560 missed edits on FaceForensics++ c23.

Run `python -m unittest discover -s ml_engine -p test_phase24.py` and `python -m unittest discover -s ml_engine -p test_v1_preview.py` with httpx installed.
