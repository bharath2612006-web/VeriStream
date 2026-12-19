// Robustness evaluation run live in the browser: how well does each fingerprint recognise an image
// after the edits that happen to photos when they are shared? Nothing here is precomputed.
import { Raster, hamming, pHash } from "../core/imaging";
import { workingGray } from "../core/fingerprint";
import { decodeImage, rasterToCanvas } from "../core/media";
import { sha256File } from "../core/bytes";
import { cosine, embed } from "./embedder";

export interface Transform {
  id: string;
  label: string;
  benign: boolean; // a change sharing apps make, which should still match
  apply: (c: HTMLCanvasElement) => Promise<Blob>;
}

const canvas = (w: number, h: number) => {
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(w));
  c.height = Math.max(1, Math.round(h));
  return c;
};
const blob = (c: HTMLCanvasElement, type = "image/png", q?: number) =>
  new Promise<Blob>((res, rej) => c.toBlob((b) => (b ? res(b) : rej(new Error("encode"))), type, q));
const draw = (src: HTMLCanvasElement, w: number, h: number, f?: (ctx: CanvasRenderingContext2D) => void) => {
  const c = canvas(w, h);
  const ctx = c.getContext("2d")!;
  ctx.imageSmoothingQuality = "high";
  if (f) f(ctx);
  else ctx.drawImage(src, 0, 0, c.width, c.height);
  return c;
};
function pixels(src: HTMLCanvasElement, fn: (d: Uint8ClampedArray, w: number, h: number) => void) {
  const c = draw(src, src.width, src.height);
  const ctx = c.getContext("2d")!;
  const img = ctx.getImageData(0, 0, c.width, c.height);
  fn(img.data, c.width, c.height);
  ctx.putImageData(img, 0, 0);
  return c;
}

export const TRANSFORMS: Transform[] = [
  { id: "jpeg", label: "JPEG quality 30", benign: true, apply: (c) => blob(c, "image/jpeg", 0.3) },
  { id: "chat", label: "Chat app (50% size, JPEG 60)", benign: true, apply: (c) => blob(draw(c, c.width / 2, c.height / 2), "image/jpeg", 0.6) },
  { id: "thumb", label: "Thumbnail (25% size)", benign: true, apply: (c) => blob(draw(c, c.width / 4, c.height / 4)) },
  {
    id: "bright",
    label: "Brightness +25%",
    benign: true,
    apply: (c) => blob(pixels(c, (d) => { for (let i = 0; i < d.length; i += 4) for (let k = 0; k < 3; k++) d[i + k] = d[i + k] * 1.25; })),
  },
  {
    id: "gray",
    label: "Black and white",
    benign: true,
    apply: (c) => blob(pixels(c, (d) => { for (let i = 0; i < d.length; i += 4) { const y = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]; d[i] = d[i + 1] = d[i + 2] = y; } })),
  },
  {
    id: "crop",
    label: "Crop to centre 75%",
    benign: true,
    apply: (c) => blob(draw(c, c.width * 0.75, c.height * 0.75, (x) => x.drawImage(c, -c.width * 0.125, -c.height * 0.125))),
  },
  {
    id: "screenshot",
    label: "Screenshot with borders",
    benign: true,
    apply: (c) =>
      blob(
        draw(c, c.width * 1.1, c.height * 1.3, (x) => {
          x.fillStyle = "#fff";
          x.fillRect(0, 0, c.width * 1.1, c.height * 1.3);
          x.fillStyle = "#e8e8e8";
          x.fillRect(0, 0, c.width * 1.1, c.height * 0.12);
          x.drawImage(c, c.width * 0.05, c.height * 0.15);
        }),
      ),
  },
  {
    id: "rotate",
    label: "Rotate 8°",
    benign: true,
    apply: (c) =>
      blob(
        draw(c, c.width, c.height, (x) => {
          x.translate(c.width / 2, c.height / 2);
          x.rotate((8 * Math.PI) / 180);
          x.drawImage(c, -c.width / 2, -c.height / 2);
        }),
      ),
  },
  {
    id: "mirror",
    label: "Mirror image",
    benign: true,
    apply: (c) =>
      blob(
        draw(c, c.width, c.height, (x) => {
          x.translate(c.width, 0);
          x.scale(-1, 1);
          x.drawImage(c, 0, 0);
        }),
      ),
  },
  {
    id: "caption",
    label: "Banner text added",
    benign: false,
    apply: (c) =>
      blob(
        draw(c, c.width, c.height, (x) => {
          x.drawImage(c, 0, 0);
          x.fillStyle = "rgba(200,0,0,.9)";
          x.fillRect(0, c.height * 0.78, c.width, c.height * 0.14);
          x.fillStyle = "#fff";
          x.font = `800 ${Math.round(c.height * 0.09)}px sans-serif`;
          x.fillText("BREAKING", c.width * 0.04, c.height * 0.88);
        }),
      ),
  },
];

export interface LabItem {
  source: number; // index into sources
  transform: string; // "original" or a transform id
  sha256: string;
  phash: string;
  vector: Float32Array;
}

export interface LabRun {
  sources: { name: string; label: string }[];
  items: LabItem[];
  ms: number;
}

export async function runLab(sources: { name: string; label: string; file: Blob }[], onProgress: (done: number, total: number, note: string) => void): Promise<LabRun> {
  const t0 = performance.now();
  const total = sources.length * (TRANSFORMS.length + 1);
  const items: LabItem[] = [];
  let done = 0;
  const add = async (source: number, transform: string, file: Blob, raster?: Raster) => {
    const r = raster ?? (await decodeImage(file));
    const bytes = new Uint8Array(await file.arrayBuffer());
    const e = await embed(r);
    items.push({ source, transform, sha256: await sha256File(bytes), phash: pHash(workingGray(r)), vector: e.vector });
    onProgress(++done, total, `${sources[source].label}: ${transform}`);
  };
  for (let s = 0; s < sources.length; s++) {
    const r = await decodeImage(sources[s].file);
    await add(s, "original", sources[s].file, r);
    const c = rasterToCanvas(r);
    for (const t of TRANSFORMS) await add(s, t.id, await t.apply(c));
  }
  return { sources: sources.map(({ name, label }) => ({ name, label })), items, ms: performance.now() - t0 };
}

export interface Pair {
  positive: boolean;
  transform: string;
  cos: number;
  ham: number;
  exact: boolean;
}

/** Every variant is compared with every registered original: same source = positive, other = negative. */
export function pairs(run: LabRun): Pair[] {
  const originals = run.items.filter((i) => i.transform === "original");
  const out: Pair[] = [];
  for (const it of run.items) {
    if (it.transform === "original") continue;
    for (const o of originals)
      out.push({ positive: o.source === it.source, transform: it.transform, cos: cosine(o.vector, it.vector), ham: hamming(o.phash, it.phash), exact: o.sha256 === it.sha256 });
  }
  // Distinct originals against each other are negatives too.
  for (const a of originals) for (const b of originals) if (a.source < b.source) out.push({ positive: false, transform: "original", cos: cosine(a.vector, b.vector), ham: hamming(a.phash, b.phash), exact: false });
  return out;
}

/** ROC curve points and area under it, for a score where higher means "same image". */
export function roc(scores: { s: number; y: boolean }[]) {
  const sorted = [...scores].sort((a, b) => b.s - a.s);
  const P = sorted.filter((x) => x.y).length || 1;
  const N = sorted.length - P || 1;
  let tp = 0,
    fp = 0,
    auc = 0,
    prevFpr = 0,
    prevTpr = 0;
  const pts: [number, number][] = [[0, 0]];
  for (let i = 0; i < sorted.length; i++) {
    if (sorted[i].y) tp++;
    else fp++;
    if (i + 1 < sorted.length && sorted[i + 1].s === sorted[i].s) continue;
    const fpr = fp / N,
      tpr = tp / P;
    auc += (fpr - prevFpr) * (tpr + prevTpr) / 2;
    pts.push([fpr, tpr]);
    prevFpr = fpr;
    prevTpr = tpr;
  }
  return { pts, auc };
}

/** Top-1 retrieval: for each variant, is the most similar original its own source? */
export function retrieval(run: LabRun, method: "cnn" | "phash" | "sha") {
  const originals = run.items.filter((i) => i.transform === "original");
  const per = new Map<string, { hit: number; n: number }>();
  for (const it of run.items) {
    if (it.transform === "original") continue;
    let best = originals[0],
      bestScore = -Infinity;
    for (const o of originals) {
      const s = method === "cnn" ? cosine(o.vector, it.vector) : method === "phash" ? -hamming(o.phash, it.phash) : o.sha256 === it.sha256 ? 1 : -1;
      if (s > bestScore) {
        bestScore = s;
        best = o;
      }
    }
    const ok = method === "sha" ? bestScore > 0 && best.source === it.source : best.source === it.source;
    const e = per.get(it.transform) ?? { hit: 0, n: 0 };
    e.n++;
    if (ok) e.hit++;
    per.set(it.transform, e);
  }
  return per;
}

/** Two principal components by power iteration, to draw the 1280-d embeddings on a page. */
export function pca2(vectors: Float32Array[]): [number, number][] {
  const n = vectors.length,
    d = vectors[0].length;
  const mean = new Float64Array(d);
  for (const v of vectors) for (let j = 0; j < d; j++) mean[j] += v[j] / n;
  const X = vectors.map((v) => Float64Array.from(v, (x, j) => x - mean[j]));
  const comps: Float64Array[] = [];
  for (let c = 0; c < 2; c++) {
    let w: Float64Array = Float64Array.from({ length: d }, (_, j) => Math.sin(j * 12.9898 + c * 78.233));
    for (let it = 0; it < 60; it++) {
      const next = new Float64Array(d);
      for (const x of X) {
        let dot = 0;
        for (let j = 0; j < d; j++) dot += x[j] * w[j];
        for (let j = 0; j < d; j++) next[j] += dot * x[j];
      }
      for (const p of comps) {
        let dot = 0;
        for (let j = 0; j < d; j++) dot += next[j] * p[j];
        for (let j = 0; j < d; j++) next[j] -= dot * p[j];
      }
      const norm = Math.hypot(...next) || 1;
      w = next.map((x) => x / norm);
    }
    comps.push(w);
  }
  return X.map((x) => comps.map((p) => x.reduce((a, v, j) => a + v * p[j], 0)) as [number, number]);
}
