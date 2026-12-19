// MobileNetV2 (ImageNet pretrained, Apache 2.0, from Google's TF Hub) run in the browser with TensorFlow.js.
// We take the 1280-dimensional global-average-pool activation as a learned visual embedding.
import * as tf from "@tensorflow/tfjs-core";
import "@tensorflow/tfjs-backend-webgl";
import "@tensorflow/tfjs-backend-cpu";
import { GraphModel, loadGraphModel } from "@tensorflow/tfjs-converter";
import { Raster, resizeRGB } from "../core/imaging";
import CLASSES from "./imagenet-classes.json";

export const EMBED_DIM = 1280;
const EMBED_NODE = "module_apply_default/MobilenetV2/Logits/AvgPool";
const LOGITS_NODE = "module_apply_default/MobilenetV2/Logits/output";
export const MODEL_NAME = "MobileNetV2 1.0 / 224 (ImageNet)";

let model: Promise<GraphModel> | null = null;
let backendName = "";

export function modelUrl(): string {
  const base = (import.meta as any).env?.BASE_URL ?? "./";
  return new URL(base + "model/model.json", location.href).toString();
}

export async function loadModel(onProgress?: (f: number) => void): Promise<GraphModel> {
  if (!model) {
    model = (async () => {
      try {
        if (!(await tf.setBackend("webgl"))) throw new Error("no webgl");
      } catch {
        await tf.setBackend("cpu");
      }
      await tf.ready();
      backendName = tf.getBackend();
      return loadGraphModel(await fetchArtifacts(onProgress));
    })();
    model.catch(() => (model = null));
  }
  return model;
}

export const backend = () => backendName;

/**
 * Fetch model.json and its weight shards ourselves, so progress is real and so a host that cannot
 * serve binary files can serve the shards base64-encoded (*.b64.txt) instead.
 */
async function fetchArtifacts(onProgress?: (f: number) => void) {
  const url = modelUrl();
  const manifest = await (await fetch(url)).json();
  const groups = manifest.weightsManifest as { paths: string[]; weights: unknown[] }[];
  const paths = groups.flatMap((g) => g.paths);
  const parts: Uint8Array[] = [];
  let done = 0;
  for (const p of paths) {
    const res = await fetch(new URL(p, url).toString());
    if (!res.ok) throw new Error(`Model shard ${p}: ${res.status}`);
    let bytes: Uint8Array;
    if (p.endsWith(".txt")) {
      const bin = atob((await res.text()).trim());
      bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    } else bytes = new Uint8Array(await res.arrayBuffer());
    parts.push(bytes);
    onProgress?.(++done / paths.length);
  }
  const total = parts.reduce((a, b) => a + b.length, 0);
  const weightData = new Uint8Array(total);
  let o = 0;
  for (const b of parts) {
    weightData.set(b, o);
    o += b.length;
  }
  return tf.io.fromMemory({
    modelTopology: manifest.modelTopology,
    weightSpecs: groups.flatMap((g) => g.weights) as tf.io.WeightsManifestEntry[],
    weightData: weightData.buffer,
    format: manifest.format,
    generatedBy: manifest.generatedBy,
    convertedBy: manifest.convertedBy,
  });
}

export interface Embedding {
  vector: Float32Array; // L2 normalised
  labels: { label: string; p: number }[];
  ms: number;
}

/** Resize to 224x224 with the same area resampling as the fingerprints, scale to [0, 1]. */
function toInput(img: Raster): Float32Array {
  const [r, g, b] = resizeRGB(img, 224, 224);
  const x = new Float32Array(224 * 224 * 3);
  for (let i = 0; i < 224 * 224; i++) {
    x[i * 3] = r[i] / 255;
    x[i * 3 + 1] = g[i] / 255;
    x[i * 3 + 2] = b[i] / 255;
  }
  return x;
}

export async function embed(img: Raster): Promise<Embedding> {
  const m = await loadModel();
  const t0 = performance.now();
  const [pool, probs] = tf.tidy(() => {
    const input = tf.tensor4d(toInput(img), [1, 224, 224, 3]);
    const [p, l] = m.execute(input, [EMBED_NODE, LOGITS_NODE]) as tf.Tensor[];
    return [tf.reshape(p, [EMBED_DIM]), tf.softmax(tf.reshape(l, [1001]))];
  });
  const vec = (await pool.data()) as Float32Array;
  const raw = (await probs.data()) as Float32Array;
  tf.dispose([pool, probs]);
  let norm = 0;
  for (const v of vec) norm += v * v;
  norm = Math.sqrt(norm) || 1;
  const vector = new Float32Array(EMBED_DIM);
  for (let i = 0; i < EMBED_DIM; i++) vector[i] = vec[i] / norm;
  const order = Array.from(raw.keys()).slice(1).sort((a, b) => raw[b] - raw[a]).slice(0, 5);
  const labels = order.map((i) => ({ label: (CLASSES as string[])[i - 1], p: raw[i] }));
  return { vector, labels, ms: performance.now() - t0 };
}

export function cosine(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/**
 * Store the embedding as signed 8-bit integers (1280 bytes instead of 5 KB). Each vector is
 * scaled so its largest component maps to 127. Cosine similarity ignores scale, so dequantizing
 * only needs to renormalise; the round trip changes cosine scores by well under 0.001.
 */
export function quantizeEmbedding(v: Float32Array): Int8Array {
  let max = 1e-12;
  for (const x of v) max = Math.max(max, Math.abs(x));
  const q = new Int8Array(v.length);
  for (let i = 0; i < v.length; i++) q[i] = Math.round((v[i] / max) * 127);
  return q;
}

export function dequantizeEmbedding(q: Int8Array): Float32Array {
  const v = new Float32Array(q.length);
  let n = 0;
  for (let i = 0; i < q.length; i++) {
    v[i] = q[i];
    n += v[i] * v[i];
  }
  n = Math.sqrt(n) || 1;
  for (let i = 0; i < q.length; i++) v[i] /= n;
  return v;
}
