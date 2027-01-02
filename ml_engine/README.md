## Phase 2.4 video service handoff

This service runs separately from the v2 image credentials app. The legacy video UI and Vite proxy are only available on codex/phase24-preview. No v2 backend route or queue schema change is included. Keep video uploads opt-in and separate from image verification.

Use Python 3.11+ with torch, torchvision, PyAV (av), opencv-python-headless, FastAPI and uvicorn. Obtain phase22-selected.pt and yunet.onnx privately from Akarsh. The service checks both against the SHA-256 values in v1_preview.py. Set VERISTREAM_CHECKPOINT and VERISTREAM_YUNET to absolute file paths, or place both in artifacts/ffpp outside version control. Run from the repository root.

```sh
python ml_engine/v1_preview.py
curl -i -H "Content-Type: video/mp4" --data-binary @sample.mp4 http://127.0.0.1:8766/analyze
```

Send raw bytes to POST /analyze on loopback. The existing v1 JSON envelope returns video_fake_score, the same combined_fake_score, null prediction and audio_fake_score, and audio_status. A 422 video_unreadable response has null scores. See contracts_draft/README.md for the Redis adapter. The X-VeriStream-Checkpoint response header identifies phase22-epoch3. The legacy model_version field alone cannot identify this revision. Preserve the revision when designing backend storage. The existing queue envelope does not carry it. Coordinate contract changes before using a revision-specific cutoff in stored reports.

### Kaggle Phase 2.2

Run `python ml_engine/package_phase22.py DATASET_ROOT artifacts/ffpp artifacts/ffpp/phase22-kaggle.zip`.
Use private inputs for Phase22-Kaggle.ipynb. Include the ZIP, the original
face.pt and any epoch files from phase22-v1-588d8fd7012c. Attach cached
frames only from that same run. New frames are temporary. Save the epoch
files from Kaggle working storage before ending a session. Reattach them
to resume. No test videos are included.

### Phase 2.2

Run VeriStream-Phase2.2.ipynb on a fresh Colab T4. Keep both ZIPs and
VeriStream-results/evaluation-056df398/face.pt on the mounted Drive.
Allow 12 GB for private RGB frame caches and checkpoints. Run all again
after interruption. Each 50-clip block and completed epoch is reused.
Validation loss selects between the starting weights and up to six new
epochs. The pilot changes several training factors together. The eight-frame
face model needs separate inference support before deployment.

### Phase 2 on Colab

Run VeriStream-Phase2.ipynb on a fresh T4 with VeriStream-Phase1.zip and
VeriStream-Phase2-additions.zip in My Drive. Keep the Phase 1 epoch 6
checkpoint in its original comparison folder. Each batch includes eight
originals and two edits per method. Four epochs compete against the initial
weights on class-balanced validation loss. Restarting rebuilds local frames
and resumes completed epochs from VeriStream/phase2-e6-balanced-v1.

### Local web preview

The preview also accepts the selected epoch 6 weights from Phase 1 run
`compare-b12c79163f`. Set `VERISTREAM_CHECKPOINT` to the downloaded
`selected.pt` and restart the preview. The local UI reads the verified
revision from X-VeriStream-Checkpoint. The queue retains the v1 family ID.
Colab reported 210/280 correct at 0.5 on the official c23 test subset,
including 20 clips previously evaluated during the pilot.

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

## Phase 2.3 held-out video evaluation

Run `python ml_engine/package_phase23.py "E:\Face forenscs" artifacts/ffpp` once from the repository root. Requires the original phase2-manifest.csv, official splits, yunet.onnx and phase22-kaggle.zip. The archive is created exclusively and stays outside Git. The notebook pins the manifest hash for this exact dataset.

Import Phase23-Kaggle.ipynb privately. Attach phase23-test.zip and the Phase 2.2 Version 2 notebook output containing selected.pt and metrics.json together. Use PyTorch, torchvision, OpenCV, NumPy and PyAV with a GPU. Enable Internet if PyAV needs installation. Save & Run All. Keep phase23/test.json and phase23/predictions.csv private. Report the primary threshold 0.48 and the predefined 0.50 reference. Earlier models used this test benchmark. Never tune on it.

Run `python -m unittest discover -s ml_engine -p test_phase23.py` for offline checks.

## Phase 2.4 local web preview

From the repo root run `python ml_engine/v1_preview.py` with torch, torchvision, PyAV, opencv-python-headless, FastAPI and uvicorn installed. The default port is 8766. The historical Phase 2.4 files were artifacts/ffpp/phase22-selected.pt (Kaggle Phase 2.2 Version 2 selected.pt) and artifacts/ffpp/yunet.onnx. Override via VERISTREAM_CHECKPOINT and VERISTREAM_YUNET. Both hashes are checked on startup. Phase 3.11 changes the default below. Phase 1 and local pilot checkpoints retain their four-frame path.

Run the standard backend and Vite dev server. Open /#engine after signing in. For demo records the browser sends the original through /local-preview. The phase22-epoch3 revision selects the experimental 0.48 cutoff. The signed demo report and the v1 queue schema are unchanged. Persisted queue results lack revision metadata and retain their legacy 0.5 display cutoff. Do not use these for Phase 2.4 decisions until the contract is coordinated.

The Phase 2.2 decoder requires 8 to 1800 frames in a single H.264 MP4 video stream, up to 32 MiB and 2073600 pixels/frame. It samples eight evenly spaced frames and applies YuNet face cropping with full-frame fallback, then averages logits before softmax. The four web thumbnails are independent. Audio presence only. Scores are uncalibrated. Phase 2.3 test results at 0.48 were 623/700 correct, 29/140 false positives and 48/560 missed edits on FaceForensics++ c23.

Run `python -m unittest discover -s ml_engine -p test_phase24.py` and `python -m unittest discover -s ml_engine -p test_v1_preview.py` with httpx installed.

## Phase 3.1 external evaluation

Run from the repository root with Python 3.11+, torch, torchvision, NumPy, PyAV and opencv-python-headless. Supply the Phase 2.4 assets under artifacts/ffpp or use --assets. Use a fresh private output directory for each run.

```powershell
python ml_engine/phase31.py E:/Datasets/Celeb-DF-v2.zip artifacts/ffpp/phase31
python -m unittest discover -s ml_engine -p test_phase31.py
```

The evaluator verifies the specific v2 archive and extracts the official list and 518 test clips beside it under Celeb-DF-v2. Existing files must match. Source tag 1 denotes genuine media. In predictions.csv, label 1 denotes manipulation. test.json reports primary metrics at 0.48 and a predeclared 0.50 reference. Face coverage is the fraction of sampled frames with a detection. Full frames are used on misses. The offline benchmark uses the Phase 2.3 eight-frame procedure without web upload restrictions. Keep this list out of training and threshold selection.

## Phase 3.2 error analysis

Use the Phase 3.1 environment with a CUDA GPU and a fresh output folder. Keep phase31.py, the extracted test files and artifacts/ffpp/phase31/predictions.csv available.

```powershell
python ml_engine/phase32.py E:/Datasets/Celeb-DF-v2.zip artifacts/ffpp/phase32
python ml_engine/report_phase32.py artifacts/ffpp/phase32
python -m unittest discover -s ml_engine -p test_phase32.py
```

The audit reproduces the eight-frame run. Histogram bin k counts clips with k frame scores at or above 0.48. The 240 misses included 99 with no such frame and 141 with at least one. Flagging any single frame would also flag 64 additional genuine clips. All 240 had eight detections. Detection alone cannot confirm the correct face was cropped.

The development comparison excludes official filenames and both filename identity IDs present in the test list. Anonymous YouTube identities cannot be verified. This leaves only IDs 59, 60 and 61, so treat the results as exploratory. At 0.48 the baseline, 16 evenly spaced frames and 1.4x wider crop variants detected 12, 10 and 5 of 45 edits, with 1, 0 and 0 false positives in 30 genuine clips. Do not tune on the official audit or reuse this development subset for independent testing. Keep audit.csv, dev.csv and diagnostics.json private.

## Phase 3.3 combined video inputs

Use Python 3.11+ and the standard library. Keep the Phase 3.2 dev.csv, official FF++ splits, local FF++ manifest, videos and Phase 2.2 ZIP. Provide a fresh output directory.

```powershell
python ml_engine/phase33.py E:/Datasets/Celeb-DF-v2.zip "E:/Face forenscs" artifacts/ffpp artifacts/ffpp/phase33
python -m unittest discover -s ml_engine -p test_phase33.py
```

Reuse the private phase22-kaggle input with phase33-addon.zip. Keep both private and follow dataset terms. Read phase33.csv from the add-on. Resolve path under the corresponding source root (ffpp or celeb), verify SHA-256 and use only the assigned split. Label 1 is manipulated. Do not recursively discover training files.

FF++ retains its original train and validation groups. Celeb-DF excludes the official list, prior diagnostic clips, unlinked YouTube originals and any file with either identity and clip number matching a protected key. This intentionally over-excludes possible matches. Reserve clip numbers 0002 and 0007 for validation across all remaining identities. Byte-identical duplicates are quarantined. The split cannot rule out re-encodes, recurring people or shared footage across datasets. Keep DFDC independent for external testing.

phase33_batches.batches(rows, epoch) shuffles deterministically and cycles smaller pools. Each batch has six FF++ and two Celeb-DF videos per class. Expect 480 batches per epoch with repeated minority samples. Evaluate each validation clip once and report each dataset separately.

## Phase 3.4 mixed-dataset fine-tuning

Import Phase34-Kaggle.ipynb privately. Attach the existing phase22-kaggle dataset, phase33-addon.zip and Version 2 outputs from notebook24b1a08f3e. Only use cloud storage permitted by dataset terms. Keep test sets out. Use a CUDA GPU, PyTorch with torch.amp.GradScaler, torchvision, OpenCV, NumPy and PyAV. Enable Internet if PyAV needs installation. The notebook uses one GPU and about 12.35 GB of temporary disk for decoded frames.

Run Save & Run All. Epoch zero evaluates the original weights. The sampler uses 480 batches of 16 with four-clip gradient accumulation microbatches. Augmentation uses clip-consistent horizontal flips, brightness/contrast, blur and JPEG recompression. Each validation source receives equal weight in model selection, and each class equal weight within source. The 0.48 threshold stays fixed. Stop after two unimproved epochs or six epochs total.

Save phase34/metrics.json, phase34/phase34-selected.pt and phase34/phase34-resume.pt. Attach the latest available resume file alongside the three original inputs to restart from that completed epoch. Temporary caches are rebuilt. If an interrupted job loses its outputs, unsaved progress is unavailable. A selected epoch of zero retains the baseline. Evaluate before deployment.

Run python -m unittest discover -s ml_engine -p test_phase34.py with VS_GPU_SMOKE=1 for a two-step local check using private assets, or omit the variable for lightweight tests. Smoke metrics are not benchmark results.

## Phase 3.5 paired evaluation

Use the Phase 3.1 dependencies on CUDA. Put the Phase 3.4 Kaggle outputs (metrics.json, phase34-selected.pt, phase34-resume.pt) and the previous Phase 2.3 predictions (phase23.csv) in artifacts/ffpp/phase34. Keep the existing Phase 2.3 ZIP, Phase 3.1 predictions and extracted Celeb-DF test videos, Phase 3.3 manifest and YuNet weights. Use a fresh output directory each run.

```powershell
python ml_engine/phase35.py "E:/Face forenscs" E:/Datasets/Celeb-DF-v2.zip artifacts/ffpp/phase35
python -m unittest discover -s ml_engine -p test_phase35.py
```

The script checks the selected tensors against the best state in the resume file, verifies test media and rejects exact training or validation duplicates. It reuses the eight-frame procedure, compares decisions at 0.48 and reports 0.50 separately. The paired CSV files contain old and new scores, with class 1 for manipulation. The final test.json includes both datasets. These repeated benchmarks can include familiar identities. Keep the test results out of threshold selection and use a new independent dataset for external assessment.

## Phase 3.6 external DFDC sample evaluation

Run from the repository root with the Phase 3.5 CUDA environment. Keep yunet.onnx, phase22-selected.pt, phase33/phase33.csv and the three Phase 3.4 outputs under artifacts/ffpp as above. Use the original Kaggle train_sample_videos.zip and a fresh output path.

```powershell
python -B -u ml_engine/phase36.py E:/Datasets/DFDC/train_sample_videos.zip artifacts/ffpp/phase36
python -B -m unittest discover -s ml_engine -p test_phase36.py
```

The script pins the local ZIP digest, checks labels and rejects byte-identical duplicates within the sample or against the training and validation manifest. Both models see the same eight video frames. No audio, training or threshold tuning is involved. In predictions.csv, old is the Phase 2.2 score and score is the Phase 3.4 score. Class 1 means manipulated. Wait for test.json before treating the CSV as complete.

Compare balanced accuracy, recall and specificity at the frozen 0.48 threshold. The 0.50 results are a reference. The labeled training sample has 323 manipulated and 77 real videos. Multiple edits can share a source. This sample cannot establish performance on the private competition test set. Keep all outputs local and private.

## Phase 3.7 DFDC error analysis

Use the pinned Phase 3.6 predictions, private weights and original ZIP. Use fresh output paths for each run.

```powershell
python -B ml_engine/phase37.py E:/Datasets/DFDC/train_sample_videos.zip artifacts/ffpp/phase37
python -B ml_engine/report_phase37.py artifacts/ffpp/phase37
```

The replay samples the original eight frames plus eight temporal bin midpoints. It reports mean-logit aggregation on each set and their union at 0.48. The original 400 scores reproduced exactly locally. The extra set alone caught 165/323 edits, the original set caught 155 and their union caught 159. Each strategy produced three false alarms. These are exploratory comparisons on the same sample. Keep the deployed decision rule frozen until validated separately.

See audit.csv and misses.csv for per-video results. Width is the median original crop side in pixels on detected baseline frames. Sharpness is the median Laplacian variance after resizing. Votes count individual frame scores reaching the video cutoff, a diagnostic only. Among 168 misses, 164 had eight face detections and 85 scored below 0.10. A face detection does not establish that the manipulated face was selected. The smallest crop quartile had 54/81 misses. These associations cannot establish causation.

## Phase 3.8 private training preparation

Reuse phase22-kaggle.zip and phase33-addon.zip. The new package holds the combined manifest and only the additional DFDC media. Keep the evaluation sample and training part separate. Use a fresh destination and the CPU environment with NumPy and OpenCV.

```powershell
python -B ml_engine/phase38.py E:/Datasets/DFDC artifacts/ffpp/phase38 E:/Datasets/DFDC/dfdc_train_part_01.zip
python -B -m unittest discover -s ml_engine -p test_phase37_38.py
```

Omit the final ZIP argument for a base-only verification. DFDC selection excludes families linked by filename to sample videos or their originals, duplicate content and exact matches to the sample or base manifest. It chooses one random edit per eligible original with a fixed seed and assigns about 20 percent of families to validation. Source grouping cannot guarantee identity separation or exclude re-encodes.

Use schedule(rows, epoch) on the combined manifest each epoch. The example epoch0.csv contains repeated draws with equal class and dataset weights. For nonblank augment_seed values call augment(rgb_frames, int(seed)) on 320-pixel uint8 RGB crops before normalization. Half of training draws get the same resizing and JPEG settings across a clip. Validate once per untouched validation video. Keep the 400 diagnostic clips out of training and tuning. After adding DFDC, use another unseen dataset for independent evaluation.

## Phase 3.9 Kaggle fine-tuning

Import Phase39-Kaggle.ipynb into a private Kaggle notebook. Attach phase22-kaggle, Phase3.3, the new phase38-addon.zip dataset and the Phase 3.4 output of notebookd5d334dcd9 containing phase34-selected.pt. Attach each once. Keep the 400-video DFDC sample and other test sets out of the notebook.

Select a GPU and use Save & Run All. The notebook uses one GPU, Kaggle PyTorch and torchvision, OpenCV, NumPy and PyAV. Enable Internet for PyAV installation if missing. CPU preprocessing builds a temporary 12 GiB face cache. Startup checks bind the weights, manifest, detector and individual clips to their expected hashes.

Train the last four feature blocks and classifier for up to six epochs, using 960 batches of 18 draws per epoch. Each batch draws three clips per dataset and class. This repeats DFDC videos frequently. Compare per-dataset metrics on 875 validation clips, including only 44 DFDC clips. Epoch 0 retains the starting weights if no epoch improves the mean balanced loss. Early stopping uses patience two.

Save phase39/metrics.json, phase39/phase39-selected.pt and phase39/phase39-resume.pt. Reattach the saved resume file with the original inputs to continue from a completed epoch. The cache is rebuilt. These outputs require separate evaluation before deployment.

Run python -B -m unittest discover -s ml_engine -p test_phase39.py in the ML environment. Set VS_PHASE39_SMOKE=1 for a reduced CPU test using local private archives and the Phase 3.4 checkpoint. Smoke results do not estimate model performance.

## Phase 3.10 local video comparison

Run from the repository root with the Phase 3.9 CPU dependencies, OpenCV and PyAV. Supply the original Kaggle PyTorch checkpoint directly even if the browser named it .zip. Keep the Phase 2.3 test ZIP, YuNet, Phase 3.5 and 3.6 predictions and Phase 3.8 manifest under artifacts/ffpp. Use a fresh destination.

```powershell
python -B -u ml_engine/phase310.py E:/Datasets "$HOME/Downloads/phase39-selected.zip" artifacts/ffpp/phase310-results
python -B -m unittest discover -s ml_engine -p test_phase310.py
```

Phase 3.9 uses eight face crops, CPU FP32 and the frozen 0.48 cutoff. The private per-clip CSVs include prior Phase 2.2 and 3.4 scores from saved runs with different hardware and precision. The script checks label alignment, file hashes, exact training duplicates and DFDC source families. Inspect test.json after completion. Paired changes compare 3.9 to 3.4.

| Video accuracy | Phase 2.2 | Phase 3.4 | Phase 3.9 |
| --- | ---: | ---: | ---: |
| FaceForensics++ (700) | 89.00% | 87.00% | 86.29% |
| Celeb-DF v2 (518) | 50.19% | 65.25% | 79.15% |
| DFDC sample (400) | 51.50% | 57.25% | 66.00% |
| Pooled (1618) | 67.31% | 72.68% | 78.99% |

Phase 3.9 missed 278 of 1223 manipulations and flagged 62 of 395 originals. Phase 3.4 missed 395 and flagged 47. All three benchmarks have been used before, including DFDC diagnostics. These results do not establish performance on unseen sources or identities. Keep the test clips out of threshold tuning.


## Phase 3.11 local preview

The default is artifacts/ffpp/phase39-selected.pt with artifacts/ffpp/yunet.onnx. Copy the selected Kaggle checkpoint bytes unchanged, even when the browser adds a ZIP extension. The expected SHA-256 is 268fcb593fbcd6112d334566425df8fd03204d30f1d70cb051da24b84b4ad91b. Startup verifies the hash, training parent, epoch, frame count, crop, image size, training threshold and YuNet hash. Only use private weights. Set VERISTREAM_CHECKPOINT to the approved phase22-selected.pt path to roll back. Restart after changing weights.

For the isolated local CPU dependencies, run from the repository root in PowerShell.

```powershell
$env:PYTHONPATH = "$(Resolve-Path artifacts/ffpp/phase39-deps);$(Resolve-Path artifacts/ffpp/python);$(Resolve-Path artifacts/ffpp/preview-deps);$(Resolve-Path ml_engine)"
python -B ml_engine/v1_preview.py
```

The Vite /local-preview proxy forwards the raw score and X-VeriStream-Checkpoint header phase39-epoch3. The existing UI uses 0.50 for this revision, while the benchmark uses 0.48. For example real/114.mp4 scores 0.49372664 and the current UI shows Real. The queue schema carries the v1 model family only. Persisted scores cannot establish a checkpoint revision. Signed demo reports remain separate. Audio presence only. No changes to the platform, contracts or score calibration.

For the private smoke test, add artifacts/ffpp/worker-deps to PYTHONPATH, set VS_PHASE311_SMOKE=1 and run python -B -m unittest test_phase311. Requires Phase 3.10 results, phase23-test.zip, the default checkpoint and YuNet. It uses real model inference with simulated queue and storage.

## Phase 3.12 error analysis

Run python -B ml_engine/phase312.py artifacts/ffpp artifacts/ffpp/phase312 with a fresh destination. Uses pinned Phase 3.10 CSVs and Phase 3.7 DFDC crop measurements. Keep report.json, errors.csv and web-differences.csv private. Errors are measured at 0.48. Web counts apply the 0.50 rule to those same saved scores. Near covers [0.38, 0.58). Extreme means a missed edit below 0.10 or an alarm at or above 0.90. Scores are uncalibrated.

At 0.48, 257 of 278 misses and 39 of 62 false alarms persisted from Phase 3.4. The model corrected 138 misses and eight false alarms, introducing 21 misses and 23 false alarms. It detected faces in all eight frames for 275 misses and every false alarm. This does not prove that the correct face was cropped. Of 129 DFDC misses, 92 scored below 0.10. Among FF++ methods, NeuralTextures had the most misses (30/140). In DFDC, misses by increasing crop width were 40/81, 23/81, 26/81 and 40/80. Sharpness showed no consistent monotonic pattern. These associations do not establish causes.

At 0.50 the same predictions yield 286 misses and 58 false alarms. No threshold was optimized using the test sets. Review face selection and temporal pooling on independent development media before changing the model.

## Phase 3.13 DFDC training expansion

Run from the repository root with the Phase 3.8 environment plus PyAV. Use a fresh output directory. Retain Phase 3.10 prediction files and the Phase 3.8 manifest for overlap checks.

```powershell
python -B ml_engine/phase313.py "$HOME/Downloads/dfdc_train_part_01.zip" E:/Datasets/DFDC/train_sample_videos.zip artifacts/ffpp/phase313
python -B -m unittest discover -s ml_engine -p test_phase313.py
```

The replacement private phase313-addon.zip contains phase313.csv and all 1,372 selected DFDC videos. Reuse the FF++ and Phase 3.3 media separately. Keep Phase 3.8 for reproducibility. The original Phase 3.9 notebook pins the previous manifest and cannot use this package unchanged.

Phase 3.13 adds 1,156 edits from the existing 86 training originals. The combined manifest has 5,522 training and 875 validation videos. All prior rows remain unchanged. The builder checks hashes and reads the first frame and frame count. It does not decode every frame. Exact hashes and family links cannot guarantee disjoint identities or detect every re-encode.

Use family_schedule(rows, epoch) with zero-based epochs. It preserves the six Phase 3.8 class and dataset quotas while cycling uniformly through DFDC training families and then through their edits without replacement until a pool is exhausted. The first schedule contains 17,280 draws and 1,241 distinct DFDC training edits. It is a sampling example only. No model has been trained or evaluated on this expansion.

## Phase 3.14 temporal experiment

Import Phase314-Kaggle.ipynb. Attach private phase22-kaggle, Phase3.3, phase313-addon.zip and Phase 3.9 output containing phase39-selected.pt. Use a GPU and enable Internet if PyAV needs installation. Keep the 400 DFDC sample clips and other test files out. Use Save & Run All.

The frozen EfficientNet encodes eight ordered crops once per session. Only the normalization, bidirectional GRU and residual classifier train. Initial correction is zero. The best mean class-balanced validation loss across three datasets wins, including epoch zero. The expanded data and changed training architecture make this a joint experiment. Separate ablation is needed to attribute gains to temporal modeling.

Keep phase314-selected.pt, phase314-resume.pt and metrics.json private. For recovery attach the saved resume checkpoint with the original inputs. Feature extraction repeats. Do not deploy these new-format weights in the current preview.

Run python -B -m unittest discover -s ml_engine -p test_phase314.py with VS_PHASE314_SMOKE=1 for a reduced CPU check using the private local inputs. Dependencies include PyTorch, torchvision, OpenCV, NumPy and PyAV.

## Phase 3.15 BiGRU benchmark

Copy the Phase 3.14 resume checkpoint unchanged to artifacts/ffpp/phase314-resume.pt. Use the Phase 3.10 CPU environment, inputs and saved results plus phase313/phase313.csv. Run each dataset separately (they can run in parallel), then merge.

```powershell
python -B -u ml_engine/phase315.py run ffpp E:/Datasets artifacts/ffpp/phase314-resume.pt artifacts/ffpp/phase315
python -B -u ml_engine/phase315.py run celeb E:/Datasets artifacts/ffpp/phase314-resume.pt artifacts/ffpp/phase315
python -B -u ml_engine/phase315.py run dfdc E:/Datasets artifacts/ffpp/phase314-resume.pt artifacts/ffpp/phase315
python -B ml_engine/phase315.py merge artifacts/ffpp/phase315
python -B -m unittest discover -s ml_engine -p test_phase315.py
```

This tests the trained epoch 2 weights, which validation loss rejected in favour of epoch 0. The script recomputes each Phase 3.9 score from the same frames and stops if it differs from the saved one. All 1,618 matched exactly. Cutoff 0.48.

| Test set | Accuracy 3.9 | BiGRU | Balanced accuracy 3.9 | BiGRU | ROC-AUC 3.9 | BiGRU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FaceForensics++ (700) | 86.29% | 86.57% | 83.66% | 81.16% | 0.924 | 0.920 |
| Celeb-DF v2 (518) | 79.15% | 78.76% | 80.64% | 79.14% | 0.902 | 0.884 |
| DFDC sample (400) | 66.00% | 70.50% | 75.49% | 74.32% | 0.813 | 0.813 |
| Pooled (1618) | 78.99% | 80.10% | 80.79% | 79.21% | 0.887 | 0.882 |

Missed edits fell from 278 to 233 while false alarms rose from 62 to 89. Pooled class-balanced log loss worsened from 0.671 to 1.136. The BiGRU shifts scores toward manipulated without improving separation. The pooled accuracy gain reflects a test mix that is 76% manipulated. Phase 3.9 stays the default. These benchmarks have been reused and cannot establish performance on unseen sources. Do not tune on them.

## Phase 3.18 independent test

The sample, cutoff and metrics were committed before download. Google's DeepFakeDetection c23 videos (28 actors) come from the FaceForensics++ server under its terms of use. `fetch` needs only the standard library, about 5.2 GB of disk and can be rerun after an interruption. Scoring uses the Phase 3.10 CPU environment. Run the three shards separately, in parallel if wanted. A stopped shard resumes.

```powershell
python ml_engine/phase318.py fetch E:/Datasets/DFD
python -B -u ml_engine/phase318.py run E:/Datasets/DFD artifacts/ffpp/phase318 0
python -B -u ml_engine/phase318.py run E:/Datasets/DFD artifacts/ffpp/phase318 1
python -B -u ml_engine/phase318.py run E:/Datasets/DFD artifacts/ffpp/phase318 2
python -B ml_engine/phase318.py merge artifacts/ffpp/phase318
python -B -m unittest discover -s ml_engine -p test_phase318.py
```

Phase 3.9 at the frozen 0.48 cutoff, on 356 originals and 357 edits:

| Measure | Result |
| --- | ---: |
| Accuracy | 71.95% |
| Balanced accuracy (95% interval) | 71.93% (67.9 to 76.0) |
| Edits caught | 315/357 (88.24%) |
| Originals wrongly flagged | 158/356 (44.38%) |
| ROC-AUC | 0.875 |

Ranking carries over to new footage better than the cutoff does. Of the 158 false alarms, 98 scored at or above 0.90, so a small cutoff change would not remove them. Flagged originals ranged from 1/18 (secret conversation) to 20/28 (walk down hall). Treat a "fake" result on unfamiliar footage as unreliable.

Two changes were made after download and before any scores were viewed. One edit has only six frames and cannot supply eight. Seven two-person originals are listed once per actor as identical files, so one copy counts. The interval resamples target actors and does not model the second person in a clip. The set dates from 2019, uses paid actors and one family of face swaps, and shares a publisher with FaceForensics++. It does not measure performance on recent generators. Do not tune on it.

## Phase 3.19 false alarm diagnosis and small trials

`phase319_cache.py` caches eight face crops for the validation clips, a balanced training subset and 230 genuine Celeb-DF YouTube clips that were never used in training. They serve as unfamiliar development footage. No test clips are read. Phase 3.9 flagged 20.9% of the YouTube clips. It flagged 32.5% of the third with the smallest faces and 11.8% of the third with the largest. Blurrier clips were also flagged more often. This is an association, not a proven cause.

`phase319_pilot.py` then fine-tuned Phase 3.9 for 25 CPU minutes per recipe. `plain` adds stronger resizing, compression and lighting changes. `blend` also adds edits made from the genuine training clips (`self_blend.py`). Results on 230 YouTube, 196 genuine validation and 679 manipulated validation clips:

| Model | YouTube AUC | Validation AUC | YouTube flagged when 90% of edits are caught |
| --- | ---: | ---: | ---: |
| Phase 3.9 | 0.925 | 0.948 | 24.8% |
| `plain` | 0.919 | 0.945 | 22.2% |
| `blend` | 0.872 | 0.926 | 34.8% |

YouTube AUC compares those clips with the manipulated validation clips. The `plain` difference from Phase 3.9 is within bootstrap noise. Neither recipe is adopted. These are short trials with training subsets and different step counts, so they do not rule out longer training.

### Published GenD weights

`clip_detector.py` rebuilds the published [GenD](https://arxiv.org/abs/2508.06248) CLIP ViT-L/14 detector (weights MIT, 1.22 GB) without running downloaded code. `phase319_clip_score.py` scored 766 cached development clips: 230 genuine YouTube, 196 genuine validation and 340 manipulated validation (every second one). Each model's cutoff was set to catch 90% of these same edits.

| Model | YouTube AUC | Validation AUC | YouTube flagged | Validation flagged |
| --- | ---: | ---: | ---: | ---: |
| Phase 3.9 | 0.916 | 0.940 | 29.1% | 18.9% |
| GenD | 0.904 | 0.970 | 31.3% | 6.1% |
| Mean of both | 0.935 | 0.974 | 13.5% | 4.1% |

The mean uses scores standardized on these clips. Its AUC gains over Phase 3.9 exclude zero in a clip bootstrap (YouTube +0.007 to +0.032). At its own 0.5 cutoff GenD flags 50.0% of the YouTube clips, 70.1% in the third with the smallest faces, and it is weak on DFDC (AUC 0.839 on 33 clips). These are development results with cutoffs chosen on the same clips, not a test. GenD was trained on FaceForensics++, so its FaceForensics++ results are not independent. Its authors also selected models on Celeb-DF++ and other sets. Overlap with these Celeb-DF clips was not checked. CPU scoring took about six seconds per video. Phase 3.9 stays the default.

### Kaggle fine-tuning

`Phase319-Kaggle.ipynb` fine-tunes GenD on the Phase 3.9 training split. Only layer normalization and the classifier train. Each edit is paired with the genuine clip it was made from and both get the same degradation, including small and blurry faces. It needs a T4 GPU, Internet and the first three Phase 3.9 inputs. The Kaggle run completed eight epochs and kept epoch 8 (mean balanced validation loss 0.344 to 0.229). Results on the same 766 development clips, each model set to catch 90% of the edits:

| Model | YouTube AUC | Validation AUC | YouTube flagged | Validation flagged |
| --- | ---: | ---: | ---: | ---: |
| Phase 3.9 | 0.916 | 0.940 | 29.1% | 18.9% |
| Fine-tuned GenD | 0.946 | 0.975 | 16.1% | 4.1% |
| Mean of both | 0.951 | 0.975 | 10.0% | 3.6% |

The validation clips also selected the epoch. The fine-tuned model still flags 29.9% of the YouTube third with the smallest faces at its own cutoff. Reproduce with:

```powershell
python -B -u ml_engine/phase319_clip_score.py artifacts/ffpp/gend/model.safetensors artifacts/ffpp/phase319/scores/tuned.csv phase319-selected.pt
python -B -m unittest discover -s ml_engine -p "test_phase319.py"
python -B -m unittest discover -s ml_engine -p "test_clip_detector.py"
```

## Phase 3.20 frozen average

`phase320.py` averages Phase 3.9 and the fine-tuned GenD model: `margin39/8 + margin_clip/2.8`, manipulated at 0.45 or above. Margins are manipulated minus genuine logits. The scales and cutoff were chosen on the 766 development clips, where the rule catches 87.9% of edits and flags 6.1% of YouTube and 2.0% of validation originals. They were committed before any test clip was scored.

The test is the Phase 3.18 DeepFakeDetection sample. This is its second use. Neither model was trained or tuned on it, but its Phase 3.9 false alarm rate motivated this work, so it is not a fully fresh test. The primary measure is balanced accuracy against Phase 3.9 on the same clips, with intervals that resample actors.

```powershell
python -B -u ml_engine/phase320.py run E:/Datasets/DFD artifacts/ffpp/phase320
python -B ml_engine/phase320.py merge artifacts/ffpp/phase320
python -B -m unittest discover -s ml_engine -p test_phase320.py
```

Results on 356 originals and 357 edits, single run at the committed settings:

| Measure | Phase 3.9 | Average | Change (95% interval, actors resampled) |
| --- | ---: | ---: | ---: |
| Accuracy | 71.95% | 91.44% | |
| Balanced accuracy | 71.93% | 91.45% | +15.3 to +23.4 points |
| Originals wrongly flagged | 158/356 (44.38%) | 14/356 (3.93%) | -47.2 to -32.8 points |
| Edits caught | 315/357 (88.24%) | 310/357 (86.83%) | -3.8 to +0.9 points |
| ROC-AUC | 0.875 | 0.955 | |

The rerun reproduced every Phase 3.18 score within 1e-7. The fine-tuned model alone has the higher AUC (0.967). That was seen after the test and does not change the frozen rule. In the secret conversation scene the average caught only 9 of 17 edits. The limits listed for Phase 3.18 still apply: 2019 face swaps, paid actors and a shared publisher with FaceForensics++. Do not tune on this result.

### Reused Phase 3.10 clips

The same frozen rule on the 1,618 older test clips, scored on a GTX 1650 Ti in full precision. All Phase 3.9 verdicts matched Phase 3.10.

| Clips | Accuracy 3.9 | Accuracy average | Edits caught 3.9 | Edits caught average | Originals flagged 3.9 | Originals flagged average |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FaceForensics++ (700) | 86.29% | 90.14% | 493/560 | 495/560 | 29/140 | 4/140 |
| Celeb-DF v2 (518) | 79.15% | 86.68% | 258/340 | 275/340 | 26/178 | 4/178 |
| DFDC sample (400) | 66.00% | 56.25% | 194/323 | 150/323 | 7/77 | 2/77 |
| Pooled (1618) | 78.99% | 80.66% | 945/1223 | 920/1223 | 62/395 | 10/395 |

Pooled ROC-AUC rose from 0.887 to 0.950 and balanced accuracy from 80.8% to 86.4%. The average is worse on DFDC, where it misses more than half of the edits even though its DFDC AUC rose from 0.813 to 0.898. The cutoff suits the other sources better than DFDC. These clips were reused and must not be used to move it.

```powershell
$env:VS_DEVICE = "cuda"   # optional, needs a CUDA build of PyTorch
python -B -u ml_engine/phase320.py bench E:/Datasets artifacts/ffpp/phase320
```

## Phase 4.1 synthetic speech detector

`audio_features.py` turns four seconds of speech into the time averages of all 25 layers of XLS-R 300M, which stays fixed. `audio_detector.py` trains a small classifier on them: a learned layer mix and one hidden layer, averaged over three seeds. It judges whether speech is synthetic. It does not identify speakers and is not connected to the worker or the app.

| Source | Use | Licence |
| --- | --- | --- |
| XLS-R 300M | Fixed speech features | Apache 2.0 |
| ASVspoof 2019 LA, 25,380 training clips | Training, as published and altered | ODC-BY |
| In-the-Wild, 26 speakers, 17,520 clips | Training and tuning | CC BY-NC |
| In-the-Wild, 28 other speakers, 14,259 clips | One final test | CC BY-NC |

In-the-Wild may only be used non-commercially, so a commercial release needs other training data. A fixed hash of the name divides its speakers.

Every tuning score comes from a model that did not train on that speaker. A linear fit on tone balance alone, with no speech content, already separates the published tuning clips with about 10% error, so a high score there can partly reflect how clips were recorded. The altered copies get a random equalizer, noise, limited bandwidth and MP3 or AAC compression, which raises that error to about 22%. The shortcut is weaker, not gone.

| Training recipe | Accuracy, published | Accuracy, altered | ROC-AUC, altered |
| --- | ---: | ---: | ---: |
| ASVspoof only | 78.08% | 79.20% | 0.866 |
| Plus In-the-Wild | 99.45% | 95.94% | 0.993 |
| Plus altered In-the-Wild | 99.75% | 99.23% | 0.9997 |

These are tuning results, and the cutoff was set on the same scores. The last recipe was chosen for its altered-clip result and frozen before any test speaker was scored: cutoff 1.0211, the equal error point of published and altered tuning scores together, `detector.pt` SHA-256 `21fe41850336be382b6385b69a071ce34ab7673f9733c85b7bdeed232b6eb022`.

The 28 test speakers come from the same collection as the tuning speakers. The test therefore covers unheard voices, not unfamiliar sources or generators. The ASVspoof-only row, trained on one collection and scored on another, is a better guide to how far accuracy can fall on those.

```powershell
python -B -u ml_engine/audio_features.py E:/Datasets/Audio artifacts/audio SET   # train, itw-tune, itw-test, each also with -aug
python -B ml_engine/audio_detector.py tune artifacts/audio artifacts/audio/detector
python -B ml_engine/audio_detector.py freeze artifacts/audio artifacts/audio/detector asv+wild-aug
python -B ml_engine/audio_detector.py test artifacts/audio artifacts/audio/detector
python -B -m unittest discover -s ml_engine -p "test_audio_*.py"
```

Results on the 28 unheard speakers, single run with the frozen detector. Intervals resample whole speakers.

| Measure | Published clips | Altered copies |
| --- | ---: | ---: |
| Accuracy | 98.46% (95.4 to 99.7) | 98.06% (95.3 to 99.2) |
| Synthetic clips caught | 3422/3623 (94.45%; 85.1 to 99.5) | 3384/3623 (93.40%; 84.9 to 98.2) |
| Genuine clips flagged | 18/10636 (0.17%; 0.02 to 0.65) | 38/10636 (0.36%; 0.13 to 1.11) |
| ROC-AUC | 0.997 | 0.995 |
| Mean over speakers, caught / flagged | 90.96% / 0.71% | 90.09% / 1.34% |

Four speakers hold 195 of the 201 missed clips: Robert Kardashian (0 of 40 caught), Adam Driver (28 of 137), Donald Trump (114 of 155) and Nick Offerman (6 of 11). The collection does not name its generators, so the cause is unknown. One possibility is a generator that the training speakers lack. Pooled accuracy hides this: on an unfamiliar kind of fake, the detector can miss nearly everything.

These speakers are now used. Do not tune on them. Deepfake-Eval-2024 audio is the planned test on unfamiliar sources and may only be used for evaluation.

## Phase 4.2 more speech tools

Phase 4.1 had only been tested on one collection. `audio_sources.py` adds two sources, and `audio_phase42.py` measures tools, speakers and readers that training never saw. The splits were committed before any clip was scored.

| Source | Training | Tuning | One final test | Licence |
| --- | --- | --- | --- | --- |
| MLAAD-tiny, English | 34 tools and 2 readers, 6,218 clips | 17 other tools and 1 reader, 2,884 clips | 13 other tools and 1 reader, 3,368 clips | Fakes CC BY-NC, recordings under the M-AILABS licence |
| MLAAD-tiny, German | | | 2,836 clips, some from tools heard in English training | as above |
| ASVspoof 5, parts `flac_T_aa` and `flac_D_aa` | Attacks A01 to A08, 7,001 clips | A09 to A12, 4,000 clips | A13 to A16 and other speakers, 3,999 clips | ODC-BY |

Related tools share a family, for example Chatterbox and Kartoffelbox, and a family stays on one side. One published test fake lasts 0.085 seconds, below the detector's 0.1 second minimum. It was left out before any test score existed.

Tuning results, as fakes caught / real clips flagged. Every row except the first chooses its cutoff on these same clips, which flatters it slightly:

| Training | MLAAD | MLAAD altered | ASVspoof 5 | ASVspoof 5 altered | Mean balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 4.1, frozen cutoff | 41.9% / 1.4% | 41.7% / 4.1% | 99.8% / 3.1% | 99.5% / 7.3% | 83.4% |
| Phase 4.1, cutoff chosen here | 61.1% / 4.2% | 63.8% / 15.8% | 100.0% / 6.8% | 99.9% / 18.1% | 85.0% |
| Plus MLAAD | 85.4% / 6.9% | 59.5% / 5.2% | 95.7% / 7.4% | 91.4% / 3.4% | 88.6% |
| Plus ASVspoof 5 | 67.8% / 4.1% | 70.5% / 12.3% | 100.0% / 2.5% | 100.0% / 14.7% | 88.1% |
| Plus both | 87.5% / 4.3% | 73.4% / 8.7% | 99.5% / 0.5% | 99.0% / 0.9% | 93.1% |

Llasa-8B stays hard: the chosen detector catches 29% of its published clips. The last recipe was chosen for the highest mean and frozen before testing: cutoff 2.2947, `detector.pt` SHA-256 `0f313fa29ddedc5661be7f8765b7ba92c7c789007e98ac81ee91db9b71b21b18`.

```powershell
python -B -u ml_engine/audio_features.py E:/Datasets/Audio artifacts/audio SET   # mlaad-train, mlaad-tune, mlaad-test, asv5-train, asv5-tune, asv5-test, each also with -aug, and mlaad-de
python -B ml_engine/audio_phase42.py baseline artifacts/audio artifacts/audio/phase42
python -B ml_engine/audio_phase42.py tune artifacts/audio artifacts/audio/phase42
python -B ml_engine/audio_phase42.py freeze artifacts/audio artifacts/audio/phase42 both
python -B ml_engine/audio_phase42.py test artifacts/audio artifacts/audio/phase42
```

Results on the unseen test sets, single run with both frozen detectors, as fakes caught / real clips flagged:

| Test set | Fakes | Real | Phase 4.1 | Phase 4.2 | ROC-AUC 4.1 | ROC-AUC 4.2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLAAD English, 13 unseen tools | 1300 | 2068 | 42.5% / 1.7% | 85.4% / 14.3% | 0.854 | 0.929 |
| The same, altered | 1300 | 2068 | 43.4% / 6.7% | 69.2% / 18.0% | 0.767 | 0.830 |
| ASVspoof 5, unseen attacks and speakers | 1999 | 2000 | 99.1% / 4.0% | 99.3% / 0.2% | 0.998 | 1.000 |
| The same, altered | 1999 | 2000 | 98.9% / 8.6% | 97.8% / 0.6% | 0.994 | 0.999 |
| MLAAD German | 1500 | 1320 | 47.2% / 12.2% | 78.5% / 2.7% | 0.780 | 0.966 |

Mean balanced accuracy, the primary measure, rose from 79.8% to 89.5%.

- **False alarms rose on one voice.** All 2,068 real English MLAAD clips are one audiobook reader. The detector flags 14.3% of them, against 1.7% before. One reader cannot show how common this is, but it can happen to a real person's recordings throughout.
- **Some tools stay hard.** On published clips it catches 35% of Griffin-Lim, 57% of Spark-TTS and 74% to 79% of VibeVoice. Phase 4.1 caught 44%, 3% and 5%.
- **Alteration hurts.** Noise, equalizing and compression lower the catch rate on unseen tools from 85% to 69%.
- German tests an unheard language, but 6 of its 15 tools were in English training or relate to one that was. Real German clips come from several readers.

As a check for regressions, both detectors were also run on the 28 In-the-Wild speakers already used in Phase 4.1. Phase 4.2 scores 98.78% on published clips (3455/3623 caught, 6/10636 flagged) against 98.46%, and 97.79% on altered copies against 98.06%.

These test sets are now used. Do not tune on them.

## Phase 4.3 more real voices

Phase 4.2 flagged 14.3% of one real audiobook reader. This phase adds real speech only, from many more people. Splits and the score were committed before any clip was scored.

| Source | Training | Tuning | One final test | Licence |
| --- | --- | --- | --- | --- |
| LibriSpeech readers | 251 people, 4,016 clips | 73 people, 1,460 clips | 73 people, 1,460 clips | CC BY 4.0 |
| CMU ARCTIC studio speakers | 6 people, 360 clips | 6 people, 240 clips | 6 people, 240 clips | Free for any purpose with its copyright notice. Some newer voices carry no licence file of their own. |

The four M-AILABS readers of Phase 4.2 appear only in parts of LibriSpeech that are not used here.

The score is the mean share of fakes caught over the four fake tuning sets, plus one minus the mean share of real clips flagged over all eight sets, halved. A first round trained for 1500 and 4000 steps. It caught more fakes, but also flagged more real speech than Phase 4.2. After seeing that, a second round added shorter training and averages with Phase 4.2, and allowed only cutoffs that flag no more real speech than Phase 4.2. Eight candidates were compared, so the winning score is slightly flattered:

| Candidate | Score | Fakes caught | Real flagged | The same, averaged with Phase 4.2 |
| --- | ---: | ---: | ---: | ---: |
| Phase 4.2, frozen cutoff | 0.9295 | 89.8% | 3.9% | |
| 300 steps | 0.9375 | 91.3% | 3.8% | 0.9385, 90.3% / 2.6% |
| 700 steps | 0.9353 | 90.9% | 3.9% | 0.9375, 90.4% / 2.8% |
| 1500 steps | 0.9391 | 91.7% | 3.9% | **0.9394, 91.2% / 3.4%** |
| 4000 steps | 0.9121 | 86.3% | 3.9% | 0.9300, 89.8% / 3.8% |

The gain is uneven. False alarms on the studio speakers fell from 5.0% to 0.8% and from 11.3% to 4.2% on altered copies, but the one M-AILABS tuning reader rose from 4.3% to 7.8%, and from 8.7% to 11.3%.

The bold candidate was frozen before testing: cutoff 1.3810, `detector.pt` SHA-256 `3b366e136772970b9b53edc076de14cd315655b2dc48053dd6b2427ab9d4aec3`.

```powershell
python -B ml_engine/audio_sources.py E:/Datasets/Audio   # copy the chosen clips out of the archives
python -B -u ml_engine/audio_features.py E:/Datasets/Audio artifacts/audio SET   # libri and arctic, each -train, -tune and -test, also with -aug
python -B ml_engine/audio_phase43.py tune artifacts/audio artifacts/audio/phase43
python -B ml_engine/audio_phase43.py freeze artifacts/audio artifacts/audio/phase43 real+4.2
python -B ml_engine/audio_phase43.py test artifacts/audio artifacts/audio/phase43
```

Real clips flagged among 79 people never heard in training or tuning, single run with both frozen detectors:

| Test set | People | Clips | Phase 4.2 | Phase 4.3 |
| --- | ---: | ---: | ---: | ---: |
| LibriSpeech | 73 | 1460 | 5 (0.3%) | 5 (0.3%) |
| The same, altered | 73 | 1460 | 5 (0.3%) | 8 (0.5%) |
| CMU ARCTIC | 6 | 240 | 8 (3.3%) | 0 (0.0%) |
| The same, altered | 6 | 240 | 13 (5.4%) | 3 (1.3%) |

The test sets of the earlier phases, **reused** and shown only as a check for regressions, as fakes caught / real clips flagged:

| Reused set | Phase 4.2 | Phase 4.3 |
| --- | ---: | ---: |
| MLAAD English, 13 tools | 85.4% / 14.3% | 87.3% / 19.8% |
| The same, altered | 69.2% / 18.0% | 72.6% / 24.4% |
| ASVspoof 5 | 99.3% / 0.2% | 99.6% / 0.3% |
| The same, altered | 97.8% / 0.6% | 98.2% / 0.7% |
| MLAAD German | 78.5% / 2.7% | 83.5% / 3.1% |
| In-the-Wild | 95.4% / 0.1% | 96.1% / 0.1% |
| The same, altered | 91.7% / 0.1% | 93.4% / 0.2% |

- **The reader that prompted this phase is not fixed.** Clips of the one real English MLAAD test reader are flagged more often than before, 19.8% against 14.3%. More real voices did not help with this reader.
- **Most other real voices were already fine.** Phase 4.2 flags 0.8% of the 1,700 new published clips and Phase 4.3 flags 0.3%. The gain comes from the studio recordings. Six studio speakers are too few to say how large it is in general.
- **More fakes are caught, partly because the detector is more suspicious.** Over the five Phase 4.2 test sets the mean balanced accuracy is 89.3% against 89.5%, so there is no overall gain there. The ranking of MLAAD English clips is slightly worse (ROC-AUC 0.921 against 0.929).
- LibriSpeech, M-AILABS and ASVspoof 5 all draw on volunteer audiobooks. ASVspoof 5 hides its speakers' names, so some LibriSpeech test readers may be in its training part. CMU ARCTIC is the more independent check.

These test sets are now used. Do not tune on them.

## Phase 4.4 fine-tuning the speech model

Phases 4.1 to 4.3 train only a small classifier on fixed XLS-R features, and more data no longer helped. `audio_phase44.py` trains part of XLS-R itself. This needs more than the local 4 GB of graphics memory, so `Phase44-Kaggle.ipynb` runs it on a Kaggle T4. 
- Two recipes start from the published XLS-R weights and the first classifier of the Phase 4.3 candidate `real`: `norms` trains layer normalization and the classifier (363,034 values), `full` trains every transformer layer with a lower learning rate (302,574,106 values). Epoch 0 is the starting point to beat.
- **`norms` did not help.** The starting point scored 0.9464 on the tuning sets (92.9% caught, 3.6% flagged). Six epochs scored 0.9367 to 0.9410. The later epochs flagged fewer real clips (2.2% to 2.6%) but caught fewer fakes (90.4% to 90.8%). The recipe is dropped from the code, which is in commit `fcd4a0b`.
- The first run then stopped in `full`, because scoring after the first epoch ran out of GPU memory. Scoring now uses smaller batches, and the notebook first rehearses the whole pipeline for a few steps.
- The upload holds 32,175 training and 8,584 tuning clips and no test clips. ASVspoof 2019 and In-the-Wild are cut down to at most 8,000 clips each. Batches are half real and half fake.
- The score and the limit on flagged real speech are those of Phase 4.3. The tuning sets have now guided three phases, so expect the tuning score to be flattering.
- All earlier test sets are used. A fair final result needs new data, for example Deepfake-Eval-2024.
- Keep the upload private. Parts of it are licensed for non-commercial use only.

```powershell
python -B -u ml_engine/audio_phase44.py pack E:/Datasets/Audio artifacts/audio E:/Datasets/Audio/phase44-kaggle
python -B ml_engine/audio_phase44.py notebook   # rewrite the notebook after a code change
```

Tuning results of `full`, from Kaggle:

| Epoch | Score | Fakes caught | Real flagged |
| --- | ---: | ---: | ---: |
| 0, starting point | 0.9464 | 92.9% | 3.6% |
| 1 | 0.9366 | 91.1% | 3.8% |
| 2 | 0.9409 | 91.9% | 3.7% |
| **3** | **0.9571** | 94.9% | 3.5% |
| 4 | 0.9449 | 91.8% | 2.8% |
| 5 | 0.9475 | 92.1% | 2.6% |
| 6 | 0.9498 | 92.5% | 2.6% |

The score moves up and down between epochs by about as much as the gain, so part of the gain of epoch 3 is luck. The saved weights are rounded to half precision. Scored again locally with the same cutoff they give 0.9545 (95.0% caught, 4.1% flagged), so the final cutoff was chosen on the local scores:

| Candidate | Score | Fakes caught | Real flagged |
| --- | ---: | ---: | ---: |
| Phase 4.2 | 0.9295 | 89.8% | 3.9% |
| Phase 4.3 | 0.9394 | 91.2% | 3.4% |
| `full`, epoch 3 | 0.9552 | 94.9% | 3.9% |
| **`full`, averaged with Phase 4.2** | **0.9557** | 93.9% | 2.7% |

The bold one was frozen before testing: cutoff 0.5620, `best-full.pt` SHA-256 `a3e03daf65bfc7229d68d06d91cd286f2bd22780b2685a1382ca46d422619e5a`.

### Fresh final test

The earlier test sets are used, so `audio_fresh.py` scores two collections that no detector here has been trained, tuned or tested on. These rules were committed before any of their clips was scored:

| Set | Real | Fake | Source | Licence |
| --- | ---: | ---: | --- | --- |
| Commercial voices | 933, from 14 YouTube videos | 933, from ElevenLabs, Amazon Polly, Hume, Speechify, Luvvoice and Kokoro | `garystafford/deepfake-audio-detection` at `fcf5344b` | CC BY 4.0 |
| Social media (ML-ITW), 14 languages | 18,168 | 6,361 | `nccm2p2/ML-ITW` at `c4a69001` | None stated, so private evaluation only |

- Counts are before leaving out Obama, Trump and Scarlett Johansson, who are also in the In-the-Wild collection, and clips shorter than 0.1 seconds.
- The ML-ITW paper (arXiv 2603.05852) links another address that is no longer public. This copy matches its numbers of clips, people, languages and platforms, but nothing on the page confirms who uploaded it.
- One Kaggle model is chosen first, on the tuning sets, with the Phase 4.3 rule. Then Phases 4.2, 4.3 and 4.4 are scored together, once, each at its own frozen cutoff.
- The primary measure is balanced accuracy averaged over commercial voices, social media in English and social media in other languages. An altered copy of the commercial set is reported too.
- The paper reports 40% to 50% equal error rate for published detectors on ML-ITW, so low scores are expected.

```powershell
python -B ml_engine/audio_fresh.py choose artifacts/audio KAGGLE_OUTPUT artifacts/audio/phase44
python -B ml_engine/audio_fresh.py test E:/Datasets/Audio artifacts/audio KAGGLE_OUTPUT artifacts/audio/phase44   # needs pyarrow
```

Results of the single run on 31 December 2026, each detector at its own frozen cutoff, as fakes caught / real clips flagged:

| Set | Real | Fake | Phase 4.2 | Phase 4.3 | Phase 4.4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Commercial voices | 933 | 933 | 91.9% / 3.4% | 92.5% / 4.6% | 92.1% / 1.4% |
| Commercial voices, altered copy | 933 | 933 | 78.9% / 3.8% | 80.1% / 4.7% | 81.2% / 2.4% |
| Social media, English | 6,616 | 1,494 | 42.8% / 3.3% | 46.5% / 3.8% | 54.6% / 2.7% |
| Social media, 13 other languages | 11,237 | 4,569 | 37.6% / 2.5% | 41.8% / 3.4% | 44.8% / 4.2% |
| **Primary measure** (mean balanced accuracy, without the altered copy) | | | **77.2%** | **78.2%** | **80.5%** |

Equal error rate of Phase 4.4: 4.2% commercial, 7.4% altered, 15.7% social English, 20.5% social other. No clip was too short.

- **Phase 4.4 is the best of the three, by 3.3 points over Phase 4.2.** Resampling whole speakers, videos and tools gives a 95% range of 0.8 to 6.1 points over Phase 4.2 and 0.2 to 4.8 over Phase 4.3. The sets were resampled separately, although some speakers appear in both social sets.
- **About half of that gain comes from one person.** The fakes of Milei on X (261 clips) went from 39% to 97% caught. Without them, English fakes caught rise only from 43.6% to 45.6%, and the overall gain is about 1.7 points. This was checked after seeing the results.
- **About half of the social media fakes are still missed.** The detector is not reliable enough to clear a social media clip as real. German (8%), Turkish (13%), Spanish (19%) and Russian (5%) fakes are mostly missed.
- **Most real voices are not flagged, but a few people are flagged often.** One Chinese speaker (yuhua, 530 clips) went from 31% to 69% flagged and causes most of the false alarms outside English. Without that speaker the rate is 1.0% for both Phase 4.2 and 4.4. Ariana Grande (22%) and Tim Cook (15%) are also flagged often.
- **ElevenLabs is the weakest commercial tool:** 76% caught, and 53% in the altered copy, against 93% or more for the other tools on published clips.
- Commercial real speech comes from only 14 videos, so its false alarm rate is uncertain.
- These sets are now used. Do not tune on them. The remaining fresh test is Deepfake-Eval-2024.

## Phase 4.5 more English tools and social-media-style audio

Phase 4.4 misses about half of the English social media fakes. Phase 4.5 stays with English and continues training the Phase 4.4 model. These choices were fixed before any Phase 4.5 clip was scored:

- **More voice tools.** The full MLAAD collection (`mueller91/MLAAD` at `d7a7baa1`, gated, CC BY-NC 4.0) has 105 English tools that MLAAD-tiny lacks. A fixed hash picks 100 clips of each. Tools of one brand stay together, and relatives of an earlier tool follow it: 57 tools train, 26 tune and 22 are kept for testing.
- **Social-media-style audio.** `audio_media.py` adds echo, background music, noise, level changes, phone bandwidth, MP3, AAC or Opus compression and short dropouts. Two thirds of the altered training clips get it, real and fake alike. Echo and music are generated by code, so they are simpler than real rooms and songs.
- **Tuning.** English MLAAD (earlier and new tuning tools), ASVspoof 5, LibriSpeech, ARCTIC and 4,000 clips of the RADAR 2026 development set (`zenodo.org/records/22110815`, CC BY 4.0), each also altered. The score is that of Phase 4.3, and a cutoff may flag at most 4% of real clips on average.
- **Choice.** The best epoch, alone or averaged with Phase 4.2, is compared with the frozen Phase 4.4 on the same tuning sets, scored locally. The best score is frozen.
- **Final test, once.** 12,000 English clips of the RADAR 2026 evaluation set, picked by a fixed hash: 4,000 real and 4,000 fake in English, 2,000 and 2,000 in Singapore English. Phases 4.2, 4.4 and 4.5 are scored together at their own cutoffs. The primary measure is balanced accuracy averaged over the two kinds of English. The new MLAAD test tools are a second test of fakes caught.
- **Limits known in advance.** Some RADAR tools (such as ElevenLabs, Fish Audio and OpenAI) are also in training, so RADAR does not measure unheard tools. The new MLAAD test tools do. The commercial voices and ML-ITW sets of Phase 4.4 are not used for any choice.

```powershell
python -B ml_engine/audio_phase45.py extract E:/Datasets/Audio
python -B -u ml_engine/audio_phase45.py pack E:/Datasets/Audio artifacts/audio E:/Datasets/Audio/phase45-kaggle
python -B ml_engine/audio_phase45.py notebook   # rewrite the notebook after a code change
```

**Result: training did not help.** No epoch beat the start, so the saved model holds exactly the Phase 4.4 weights. The final test was not run and its clips stay unscored. Kaggle tuning results, each at the best cutoff that flags at most 4% of real clips on average:

| Epoch | Score | RADAR AUC | RADAR altered AUC | English tools AUC | English tools altered AUC |
|---|---|---|---|---|---|
| 0 (Phase 4.4) | **0.902** | 0.942 | 0.913 | **0.965** | **0.917** |
| 1 | 0.850 | 0.962 | 0.931 | 0.887 | 0.778 |
| 5 (best trained) | 0.899 | **0.974** | 0.953 | 0.959 | 0.888 |
| 6 | 0.893 | **0.974** | **0.953** | 0.954 | 0.877 |

RADAR improved while the English tools got worse. The real side of the English tools is a single audiobook speaker (`mary_ann`), and most flagged real clips are hers (18% to 20% in the last epochs, against at most 0.5% in RADAR), so that one voice largely sets the cutoff. ASVspoof 5 stayed near perfect.

## Phase 4.6 gentler training and mixed weights

`audio_phase46.py` uses the Phase 4.5 upload unchanged. These choices were fixed after the Phase 4.5 tuning results above and before any Phase 4.6 or final test clip was scored:

- **Two plans**, both starting from Phase 4.4: `gentle` (learning rate 3e-6, 4 epochs) and `full` (1e-5, 6 epochs, as in Phase 4.5).
- **Mixed weights.** The trained weights are averaged with those of the start, and the mixes are scored: shares 0.5 and 1 at epochs 2 and 4 of `gentle`, and 0.25, 0.5 and 0.75 at epochs 5 and 6 of `full`.
- **Tuning sets, score, 4% limit, choice and the single final test are those of Phase 4.5**, with 4.6 in place of 4.5. If nothing beats the start, the final test is not spent.
- **Known limits.** Ten mixes compete on the same tuning clips, so the winning tuning score is slightly optimistic. The one-speaker weakness of the English tuning set remains.

```powershell
python -B ml_engine/audio_phase46.py notebook
# The Kaggle results go to artifacts/audio/phase46-kaggle
python -B -u ml_engine/audio_radar.py tune E:/Datasets/Audio artifacts/audio E:/Datasets/Audio/phase45-kaggle artifacts/audio/phase45 4.2 4.4 4.6
python -B ml_engine/audio_radar.py choose artifacts/audio artifacts/audio/phase45
python -B -u ml_engine/audio_radar.py test E:/Datasets/Audio artifacts/audio artifacts/audio/phase45
```
