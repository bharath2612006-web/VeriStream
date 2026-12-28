# Machine learning and computer vision

The ML problem VeriStream solves is **near-duplicate image retrieval under real-world transformations**: given a copy that has been recompressed, resized, cropped, recoloured or edited, find the credential for the image it came from, then locate what differs. This is a well-posed problem with a clear ground truth, unlike open-ended deepfake detection (see *Why not a deepfake classifier?* below).

## 1. Learned embedding: MobileNetV2

- **Model.** MobileNetV2 (width 1.0, 224×224 input) pretrained on ImageNet-1k, Google's TF Hub release converted to the TensorFlow.js graph format (Apache 2.0, about 14 MB). It runs in the browser on the GPU through WebGL, with a CPU fallback.
- **Architecture in one breath.** A 3×3 convolution followed by 17 *inverted residual* blocks: each expands channels with a 1×1 convolution, filters spatially with a cheap 3×3 *depthwise* convolution, then projects back down with a linear 1×1 convolution (no ReLU on the bottleneck, to avoid destroying information in low dimensions). Residual connections join blocks of equal shape. A final 1×1 convolution to 1280 channels and global average pooling produce the feature vector; a fully connected layer maps that to 1001 ImageNet logits. About 3.5M parameters and 300M multiply-adds, which is why it runs in a browser tab.
- **Embedding.** We read the 1280-d global-average-pool activation (`MobilenetV2/Logits/AvgPool`), not the class probabilities. Those features encode shapes, textures and object parts learned from 1.2M photos, so they are stable under pixel-level changes that do not change what the picture shows. This is **transfer learning**: the network was never trained on our task, but its intermediate representation transfers to it.
- **Preprocessing.** Area-average resize to 224×224 (our own deterministic resampler, identical in every browser), RGB scaled to [0, 1] as the TF Hub module expects.
- **Similarity.** Vectors are L2-normalised, so cosine similarity is a dot product. Same image after edits: typically 0.85–1.0. Different images: typically below 0.5.
- **Storage.** Each vector is quantised to int8 (scaled so the largest component is ±127): 1280 bytes instead of 5 KB, with a negligible effect on cosine (renormalising after dequantisation absorbs the scale).
- **Search.** Exact nearest neighbour (matrix–vector product, NumPy on the server, a loop in the browser log). An approximate index such as HNSW is the standard next step at scale.
- **Explainability touch.** The same forward pass gives ImageNet labels, shown in the UI as "what the model saw", so users can see the network's view of the image.

## 2. Perceptual hash (pHash)

A classical, non-learned fingerprint used as a fast first filter and a second opinion:

1. Convert to luminance, area-resize to 32×32.
2. 2D DCT-II (the transform inside JPEG).
3. Keep the top-left 8×8 block: the lowest spatial frequencies, i.e. the coarse structure.
4. Set each of the 64 bits to 1 if its coefficient is above the median of the 63 AC coefficients.

Distance is Hamming distance (0–64). Re-encoding and resizing barely move the low frequencies, so distances stay small. Crops, rotations and mirroring move all of them, so pHash fails there. That is exactly the gap the CNN fills, and the lab shows it.

## 3. Tamper localization

Once a candidate is cryptographically confirmed, VeriStream compares the copy with what the publisher signed: a 128×128 grey thumbnail (committed by a Merkle root over 256 tiles) and a 32×32 colour map.

1. **Alignment.** If the copy's aspect ratio differs, it was probably cropped. We search crop boxes inside the original that would produce that aspect ratio (widths from 100% down to 45% in 2.5% steps, every position) and score each by **normalised cross-correlation** at 64×64, then refine the best box at 128×128 ±2 px. NCC is invariant to brightness and contrast, so filters do not confuse the search.
2. **Global photometric fit.** Least-squares fit `copy ≈ gain × original + offset` over the overlap, done twice: the second fit drops the 25% worst-fitting pixels, so a large local edit cannot masquerade as a global brightness change (robust regression).
3. **Residuals per tile.** For each 8×8 tile: mean absolute residual after the fit, plus 0.35 × the difference in local gradient magnitude (catches inpainting or cloning that preserves average brightness), plus excess chroma difference from the colour map (catches recolouring that keeps luminance).
4. **Robust threshold.** A tile is flagged if its score exceeds `max(10, median + 6 × MAD)`, where MAD is the median absolute deviation of all tile scores. Median and MAD ignore outliers, so the threshold adapts to how noisy this particular copy is (a heavily compressed copy raises the floor; real edits still stand out).
5. **Regions.** Flagged tiles are grouped by 8-connectivity into regions with bounding boxes, drawn on both images.

On the included samples this finds the removed shuttle model (about 12% of tiles), the duplicated rocket (about 5%) and the recoloured cup (about 29%), and flags nothing on the recompressed, resized and cropped copies (unit tests in `frontend/tests/localize.test.ts`).

## 4. Decision thresholds and evaluation

A copy is a candidate match if **cosine ≥ 0.65 or pHash distance ≤ 10**. The cryptographic checks and the tile comparison then decide the verdict, so a false candidate cannot become a false "authentic": at worst it shows up as heavily modified.

The **How it works > AI model** page measures this live: 6 source images × 10 transformations (JPEG q30, chat-app resize + JPEG, 25% thumbnail, +25% brightness, greyscale, 75% centre crop, screenshot with borders, 8° rotation, mirror, banner text), each compared with every original. It reports:

- **Top-1 retrieval** per transformation and method (SHA-256, pHash, CNN).
- **ROC curves and AUC** over all same-image vs different-image pairs.
- **Score distributions** with the operating threshold.
- **A PCA projection** of all 66 embeddings to 2-D (power iteration on the centred data), where each image and its variants form a tight cluster.

See the *Results* section below for one run. The sample is deliberately small; it demonstrates the method and the relative strengths, not a production benchmark. A real evaluation would use a near-duplicate benchmark such as the DISC21 / Copydays style transformations over thousands of images, and calibrate the threshold for a target false-match rate.

## 5. Why not a deepfake classifier?

The first version of this project trained EfficientNet-B0 on FaceForensics++ frames to label videos real or fake (`ml_engine/`). On held-out validation clips it stayed close to chance (ROC-AUC 0.50–0.55). That is consistent with the research: detectors learn artefacts of the generators and compression settings they were trained on, and generalise poorly to new ones; every new generator restarts the arms race. Provenance flips the question from "is this fake?" (unanswerable in general) to "is this what the publisher released, and what changed?" (answerable with cryptography plus robust matching). It is also the direction the industry took: C2PA content credentials, camera-level signing (Leica, Sony, Nikon), and platform labels built on them.

## Results

One run of the evaluation (headless Chromium, software WebGL, 31 s, 66 images, 375 comparisons). Your browser re-runs it live; numbers can move slightly between runs and GPUs.

| Metric | SHA-256 | pHash | CNN embedding |
|---|---|---|---|
| ROC AUC, same vs different image | n/a (binary) | 0.935 | **1.000** |
| Top-1 retrieval, all 60 edited copies | 0 / 60 | 51 / 60 | **60 / 60** |
| Retrieval on 75% crops | 0 / 6 | 4 / 6 | 6 / 6 |
| Retrieval on mirrored copies | 0 / 6 | 1 / 6 | 6 / 6 |

At the app's operating point (cosine ≥ 0.65 or pHash ≤ 10 bits) 98% of edited copies (59 of 60) became candidates and there were no false matches between different images; the highest cosine between two different images was 0.42. Before choosing 0.65 we ran with 0.80, which matched 93% of edited copies: the misses were mirrored and bordered-screenshot copies scoring around 0.6, which is what moved the threshold down. Six images is far too few to claim a false-match rate; see section 4.
