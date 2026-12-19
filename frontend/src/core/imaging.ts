// Deterministic image processing used for fingerprints. Everything here is plain math on
// pixel arrays (no canvas smoothing), so the browser, Node tests and every browser vendor agree.

export interface Raster {
  width: number;
  height: number;
  data: Uint8ClampedArray | Uint8Array; // RGBA
}

export interface Gray {
  width: number;
  height: number;
  data: Float32Array; // 0..255
}

export function toGray(img: Raster): Gray {
  const n = img.width * img.height;
  const out = new Float32Array(n);
  const d = img.data;
  for (let i = 0; i < n; i++) out[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
  return { width: img.width, height: img.height, data: out };
}

/** Area (box) resampling of one channel: every output pixel averages the exact source area it covers. */
function resampleAxis(src: Float32Array, sw: number, sh: number, dw: number, horizontal: boolean): Float32Array {
  const outW = horizontal ? dw : sw;
  const outH = horizontal ? sh : dw;
  const out = new Float32Array(outW * outH);
  const sLen = horizontal ? sw : sh;
  const scale = sLen / dw;
  const lines = horizontal ? sh : sw;
  for (let o = 0; o < dw; o++) {
    const a = o * scale;
    const b = a + scale;
    const i0 = Math.floor(a);
    const i1 = Math.min(Math.ceil(b), sLen);
    for (let line = 0; line < lines; line++) {
      let acc = 0;
      for (let i = i0; i < i1; i++) {
        const w = Math.min(i + 1, b) - Math.max(i, a);
        if (w <= 0) continue;
        acc += w * (horizontal ? src[line * sw + i] : src[i * sw + line]);
      }
      if (horizontal) out[line * outW + o] = acc / scale;
      else out[o * outW + line] = acc / scale;
    }
  }
  return out;
}

export function resizeGray(g: Gray, w: number, h: number): Gray {
  const a = resampleAxis(g.data, g.width, g.height, w, true);
  const b = resampleAxis(a, w, g.height, h, false);
  return { width: w, height: h, data: b };
}

/** Resize each RGB channel with area resampling. Returns planar float channels. */
export function resizeRGB(img: Raster, w: number, h: number): [Float32Array, Float32Array, Float32Array] {
  const n = img.width * img.height;
  const ch = [0, 1, 2].map((c) => {
    const p = new Float32Array(n);
    for (let i = 0; i < n; i++) p[i] = img.data[i * 4 + c];
    return resizeGray({ width: img.width, height: img.height, data: p }, w, h).data;
  });
  return ch as [Float32Array, Float32Array, Float32Array];
}

/** Crop a gray image to a box given in pixels. */
export function cropGray(g: Gray, x: number, y: number, w: number, h: number): Gray {
  const out = new Float32Array(w * h);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) out[j * w + i] = g.data[(y + j) * g.width + (x + i)];
  return { width: w, height: h, data: out };
}

// ---------- 2D DCT-II, used by the perceptual hash ----------
const cosCache = new Map<number, Float32Array>();
function cosTable(n: number): Float32Array {
  let t = cosCache.get(n);
  if (!t) {
    t = new Float32Array(n * n);
    for (let k = 0; k < n; k++) for (let i = 0; i < n; i++) t[k * n + i] = Math.cos(((2 * i + 1) * k * Math.PI) / (2 * n));
    cosCache.set(n, t);
  }
  return t;
}

export function dct2(block: Float32Array, n: number): Float32Array {
  const c = cosTable(n);
  const tmp = new Float32Array(n * n);
  const out = new Float32Array(n * n);
  for (let y = 0; y < n; y++)
    for (let k = 0; k < n; k++) {
      let s = 0;
      for (let x = 0; x < n; x++) s += block[y * n + x] * c[k * n + x];
      tmp[y * n + k] = s;
    }
  for (let k = 0; k < n; k++)
    for (let x = 0; x < n; x++) {
      let s = 0;
      for (let y = 0; y < n; y++) s += tmp[y * n + x] * c[k * n + y];
      out[k * n + x] = s;
    }
  return out;
}

/**
 * pHash: shrink to 32x32 gray, take the 2D DCT, keep the 8x8 lowest frequencies
 * (skipping the DC term) and set one bit per coefficient above their median.
 * Survives resizing, recompression and mild colour changes; breaks under crops and rotation.
 */
export function pHash(g: Gray): string {
  const small = resizeGray(g, 32, 32);
  const d = dct2(small.data, 32);
  const coeffs: number[] = [];
  for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) coeffs.push(d[y * 32 + x]);
  const ac = coeffs.slice(1);
  const sorted = [...ac].sort((a, b) => a - b);
  const median = (sorted[31] + sorted[32]) / 2;
  let bits = "";
  for (const v of coeffs) bits += v > median ? "1" : "0";
  let hex = "";
  for (let i = 0; i < 64; i += 4) hex += parseInt(bits.slice(i, i + 4), 2).toString(16);
  return hex;
}

export function hamming(a: string, b: string): number {
  let d = 0;
  for (let i = 0; i < a.length; i++) {
    let x = parseInt(a[i], 16) ^ parseInt(b[i], 16);
    while (x) {
      d += x & 1;
      x >>= 1;
    }
  }
  return d;
}

export const THUMB = 128; // gray thumbnail edge used for tamper localization
export const GRID = 16; // 16 x 16 tiles of 8 x 8 thumbnail pixels
export const COLOR = 32; // colour thumbnail edge

/** Quantize a float plane to bytes. */
export function quantize(p: Float32Array): Uint8Array {
  const out = new Uint8Array(p.length);
  for (let i = 0; i < p.length; i++) out[i] = Math.max(0, Math.min(255, Math.round(p[i])));
  return out;
}

/** Tile t (row major) of a THUMB x THUMB plane as the 64 bytes the Merkle leaf commits to. */
export function tileBytes(thumb: Uint8Array, t: number): Uint8Array {
  const size = THUMB / GRID;
  const ty = Math.floor(t / GRID);
  const tx = t % GRID;
  const out = new Uint8Array(size * size + 2);
  out[0] = ty;
  out[1] = tx;
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) out[2 + y * size + x] = thumb[(ty * size + y) * THUMB + tx * size + x];
  return out;
}
