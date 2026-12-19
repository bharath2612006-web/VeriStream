// Tamper localization: line the suspect copy up with the signed original's thumbnail,
// cancel global edits (brightness, contrast, recompression), and map what is left.
import { COLOR, GRID, Gray, THUMB, resizeGray } from "./imaging";

export interface Alignment {
  box: { x: number; y: number; w: number; h: number }; // in original's normalised [0,1] coordinates
  ncc: number; // normalised cross correlation at the best position
  cropped: boolean;
}

export interface Region {
  x: number;
  y: number;
  w: number;
  h: number; // normalised
  tiles: number;
  strength: number;
}

export interface Localization {
  alignment: Alignment;
  scores: Float32Array; // GRID*GRID residual score per tile (NaN = outside the copy)
  changed: boolean[];
  changedFraction: number;
  regions: Region[];
  gain: number;
  offset: number; // global brightness/contrast fit query ≈ gain * original + offset
  colorShift: number; // mean colour difference after the fit, 0..255
  aligned: Uint8Array; // the copy resampled into the original's frame (THUMB x THUMB), for display
  mask: Uint8Array; // 1 where `aligned` has data
}

function ncc(a: Float32Array, b: Float32Array): number {
  let ma = 0,
    mb = 0;
  for (let i = 0; i < a.length; i++) {
    ma += a[i];
    mb += b[i];
  }
  ma /= a.length;
  mb /= b.length;
  let sab = 0,
    saa = 0,
    sbb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i] - ma,
      y = b[i] - mb;
    sab += x * y;
    saa += x * x;
    sbb += y * y;
  }
  return sab / (Math.sqrt(saa * sbb) || 1);
}

/**
 * Search crop boxes inside the original that would produce the copy's aspect ratio,
 * scoring each by normalised cross correlation at 64 px, then refining at 128 px.
 */
export function align(original: Uint8Array, origW: number, origH: number, copy: Gray): Alignment {
  const S = 64;
  const orig64 = resizeGray({ width: THUMB, height: THUMB, data: Float32Array.from(original) }, S, S).data;
  const aOrig = origW / origH;
  const aCopy = copy.width / copy.height;
  let best = { box: { x: 0, y: 0, w: 1, h: 1 }, ncc: -2, cropped: false };
  const sameAspect = Math.abs(aCopy / aOrig - 1) < 0.02;
  if (sameAspect) {
    const q = resizeGray(copy, S, S).data;
    best = { box: { x: 0, y: 0, w: 1, h: 1 }, ncc: ncc(q, orig64), cropped: false };
    if (best.ncc > 0.97) return best;
  }
  for (let wn = 1; wn >= 0.45; wn -= 0.025) {
    let hn = (wn * aOrig) / aCopy;
    let w = wn;
    if (hn > 1) {
      w = wn / hn;
      hn = 1;
    }
    const bw = Math.round(w * S),
      bh = Math.round(hn * S);
    if (bw < 12 || bh < 12) continue;
    const q = resizeGray(copy, bw, bh).data;
    const patch = new Float32Array(bw * bh);
    const step = bw * bh > 2000 ? 2 : 1;
    for (let y = 0; y + bh <= S; y += step)
      for (let x = 0; x + bw <= S; x += step) {
        for (let j = 0; j < bh; j++) for (let i = 0; i < bw; i++) patch[j * bw + i] = orig64[(y + j) * S + x + i];
        const score = ncc(q, patch);
        if (score > best.ncc) best = { box: { x: x / S, y: y / S, w: bw / S, h: bh / S }, ncc: score, cropped: bw < S || bh < S };
      }
  }
  // Refine the position at full thumbnail resolution, +/- 2 px.
  const T = THUMB;
  const bw = Math.round(best.box.w * T),
    bh = Math.round(best.box.h * T);
  if (best.cropped) {
    const q = resizeGray(copy, bw, bh).data;
    const patch = new Float32Array(bw * bh);
    const x0 = Math.round(best.box.x * T),
      y0 = Math.round(best.box.y * T);
    for (let dy = -2; dy <= 2; dy++)
      for (let dx = -2; dx <= 2; dx++) {
        const x = x0 + dx,
          y = y0 + dy;
        if (x < 0 || y < 0 || x + bw > T || y + bh > T) continue;
        for (let j = 0; j < bh; j++) for (let i = 0; i < bw; i++) patch[j * bw + i] = original[(y + j) * T + x + i];
        const score = ncc(q, patch);
        if (score >= best.ncc) best = { box: { x: x / T, y: y / T, w: bw / T, h: bh / T }, ncc: score, cropped: true };
      }
  }
  return best;
}

/** Fit copy ≈ gain * original + offset by least squares over the overlapping pixels. */
function linearFit(orig: Uint8Array, copy: Uint8Array, mask: Uint8Array) {
  let n = 0,
    sx = 0,
    sy = 0,
    sxx = 0,
    sxy = 0;
  for (let i = 0; i < orig.length; i++) {
    if (!mask[i]) continue;
    n++;
    sx += orig[i];
    sy += copy[i];
    sxx += orig[i] * orig[i];
    sxy += orig[i] * copy[i];
  }
  const den = n * sxx - sx * sx;
  const gain = den ? (n * sxy - sx * sy) / den : 1;
  return { gain, offset: (sy - gain * sx) / (n || 1) };
}

export function localize(
  origThumb: Uint8Array,
  origColor: Uint8Array,
  origW: number,
  origH: number,
  copy: Gray,
  copyColor: Uint8Array | null,
): Localization {
  const alignment = align(origThumb, origW, origH, copy);
  const T = THUMB;
  const bx = Math.round(alignment.box.x * T),
    by = Math.round(alignment.box.y * T);
  const bw = Math.round(alignment.box.w * T),
    bh = Math.round(alignment.box.h * T);
  const placed = resizeGray(copy, bw, bh).data;
  const aligned = new Uint8Array(T * T);
  const mask = new Uint8Array(T * T);
  for (let j = 0; j < bh; j++)
    for (let i = 0; i < bw; i++) {
      const k = (by + j) * T + bx + i;
      aligned[k] = Math.max(0, Math.min(255, Math.round(placed[j * bw + i])));
      mask[k] = 1;
    }
  // Robust fit: fit once, drop the 25% worst-fitting pixels (likely the edit itself), fit again.
  const first = linearFit(origThumb, aligned, mask);
  const r0: number[] = [];
  for (let i = 0; i < T * T; i++) if (mask[i]) r0.push(Math.abs(aligned[i] - (first.gain * origThumb[i] + first.offset)));
  const cut = [...r0].sort((a, b) => a - b)[Math.floor(r0.length * 0.75)] ?? Infinity;
  const inliers = new Uint8Array(T * T);
  for (let i = 0; i < T * T; i++) inliers[i] = mask[i] && Math.abs(aligned[i] - (first.gain * origThumb[i] + first.offset)) <= cut ? 1 : 0;
  const { gain, offset } = linearFit(origThumb, aligned, inliers);

  // Residual after removing the global fit, blurred slightly so JPEG noise averages out.
  const resid = new Float32Array(T * T);
  for (let i = 0; i < T * T; i++) resid[i] = mask[i] ? Math.abs(aligned[i] - (gain * origThumb[i] + offset)) : 0;

  // Structural term: compare local gradients so texture removal (inpainting, cloning) shows even
  // when average brightness is preserved.
  const grad = (p: Uint8Array | Float32Array, x: number, y: number) => {
    const c = p[y * T + x];
    return Math.abs(p[y * T + Math.min(T - 1, x + 1)] - c) + Math.abs(p[Math.min(T - 1, y + 1) * T + x] - c);
  };

  const size = T / GRID;
  const scores = new Float32Array(GRID * GRID);
  for (let ty = 0; ty < GRID; ty++)
    for (let tx = 0; tx < GRID; tx++) {
      let n = 0,
        covered = 0,
        r = 0,
        gdiff = 0;
      for (let y = ty * size; y < (ty + 1) * size; y++)
        for (let x = tx * size; x < (tx + 1) * size; x++) {
          n++;
          if (!mask[y * T + x]) continue;
          covered++;
          r += resid[y * T + x];
          gdiff += Math.abs(grad(aligned, x, y) - gain * grad(origThumb, x, y));
        }
      scores[ty * GRID + tx] = covered / n < 0.85 ? NaN : r / covered + 0.35 * (gdiff / covered);
    }

  // Colour: compare the 32x32 RGB thumbnails in the same frame (catches recolouring that keeps luminance).
  let colorShift = 0;
  if (copyColor) {
    const C = COLOR;
    const per = C / GRID;
    const cs = new Float32Array(GRID * GRID);
    let tot = 0,
      cnt = 0;
    // Resample the copy's colour (full frame) into the alignment box.
    const cbw = Math.max(1, Math.round(alignment.box.w * C)),
      cbh = Math.max(1, Math.round(alignment.box.h * C));
    const cbx = Math.round(alignment.box.x * C),
      cby = Math.round(alignment.box.y * C);
    const planes = [0, 1, 2].map((c) =>
      resizeGray({ width: C, height: C, data: Float32Array.from(copyColor.subarray(c * C * C, (c + 1) * C * C)) }, cbw, cbh).data,
    );
    const chroma = (rgb: number[]) => {
      const m = (rgb[0] + rgb[1] + rgb[2]) / 3;
      return [rgb[0] - m, rgb[1] - m, rgb[2] - m];
    };
    for (let y = 0; y < cbh; y++)
      for (let x = 0; x < cbw; x++) {
        const ox = cbx + x,
          oy = cby + y;
        if (ox >= C || oy >= C) continue;
        const o = chroma([0, 1, 2].map((c) => origColor[c * C * C + oy * C + ox]));
        const q = chroma([0, 1, 2].map((c) => planes[c][y * cbw + x]));
        const d = Math.hypot(o[0] - q[0], o[1] - q[1], o[2] - q[2]);
        tot += d;
        cnt++;
        cs[Math.floor(oy / per) * GRID + Math.floor(ox / per)] += d / (per * per);
      }
    colorShift = cnt ? tot / cnt : 0;
    for (let i = 0; i < scores.length; i++) if (!Number.isNaN(scores[i])) scores[i] += 0.5 * Math.max(0, cs[i] - colorShift);
  }

  // Robust threshold: tiles well above the typical residual of this copy are flagged.
  const valid = Array.from(scores).filter((v) => !Number.isNaN(v)).sort((a, b) => a - b);
  const median = valid[Math.floor(valid.length / 2)] ?? 0;
  const mad = valid.length ? valid.map((v) => Math.abs(v - median)).sort((a, b) => a - b)[Math.floor(valid.length / 2)] : 0;
  const threshold = Math.max(10, median + 6 * Math.max(mad, 1.2));
  const changed = Array.from(scores).map((v) => !Number.isNaN(v) && v > threshold);
  const regions = connectedRegions(changed, scores);
  const total = valid.length || 1;
  return {
    alignment,
    scores,
    changed,
    changedFraction: changed.filter(Boolean).length / total,
    regions,
    gain,
    offset,
    colorShift,
    aligned,
    mask,
  };
}

function connectedRegions(changed: boolean[], scores: Float32Array): Region[] {
  const seen = new Uint8Array(changed.length);
  const out: Region[] = [];
  for (let i = 0; i < changed.length; i++) {
    if (!changed[i] || seen[i]) continue;
    const stack = [i];
    seen[i] = 1;
    let x0 = GRID,
      y0 = GRID,
      x1 = 0,
      y1 = 0,
      n = 0,
      s = 0;
    while (stack.length) {
      const k = stack.pop()!;
      const x = k % GRID,
        y = Math.floor(k / GRID);
      n++;
      s += scores[k];
      x0 = Math.min(x0, x);
      y0 = Math.min(y0, y);
      x1 = Math.max(x1, x);
      y1 = Math.max(y1, y);
      for (const [dx, dy] of [
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1],
        [1, 1],
        [-1, -1],
        [1, -1],
        [-1, 1],
      ]) {
        const nx = x + dx,
          ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= GRID || ny >= GRID) continue;
        const nk = ny * GRID + nx;
        if (changed[nk] && !seen[nk]) {
          seen[nk] = 1;
          stack.push(nk);
        }
      }
    }
    out.push({ x: x0 / GRID, y: y0 / GRID, w: (x1 - x0 + 1) / GRID, h: (y1 - y0 + 1) / GRID, tiles: n, strength: s / n });
  }
  return out.sort((a, b) => b.tiles * b.strength - a.tiles * a.strength);
}
