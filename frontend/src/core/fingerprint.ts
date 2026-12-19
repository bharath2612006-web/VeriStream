// Turns decoded pixels into the three fingerprints VeriStream commits to.
import { Bytes, sha256Hex, toHex } from "./bytes";
import { COLOR, GRID, Gray, Raster, THUMB, pHash, quantize, resizeGray, resizeRGB, tileBytes, toGray } from "./imaging";
import { buildTree, leafHash, rootFromLeafHashes } from "./merkle";

export interface Fingerprint {
  width: number;
  height: number;
  phash: string; // 64-bit perceptual hash (hex)
  thumb: Uint8Array; // THUMB x THUMB gray, aspect normalised
  color: Uint8Array; // COLOR x COLOR x 3 RGB planar
  tileLeaves: Bytes[]; // RFC 9162 leaf hashes of the GRID x GRID tiles
  tileRoot: string; // Merkle root committed in the manifest
  gray: Gray; // working copy (max 512 px) used for crop alignment
  ms: number;
}

/** Working resolution for analysis. Larger images are area-downsampled first. */
export function workingGray(img: Raster, max = 512): Gray {
  const g = toGray(img);
  const s = Math.min(1, max / Math.max(g.width, g.height));
  if (s === 1) return g;
  return resizeGray(g, Math.max(1, Math.round(g.width * s)), Math.max(1, Math.round(g.height * s)));
}

export function tileLeavesOf(thumb: Uint8Array): Bytes[] {
  const leaves: Bytes[] = [];
  for (let t = 0; t < GRID * GRID; t++) leaves.push(leafHash(tileBytes(thumb, t)));
  return leaves;
}

export function fingerprint(img: Raster): Fingerprint {
  const t0 = performance.now();
  const gray = workingGray(img);
  const thumb = quantize(resizeGray(gray, THUMB, THUMB).data);
  const [r, g, b] = resizeRGB(img, COLOR, COLOR);
  const color = new Uint8Array(COLOR * COLOR * 3);
  color.set(quantize(r), 0);
  color.set(quantize(g), COLOR * COLOR);
  color.set(quantize(b), 2 * COLOR * COLOR);
  const tileLeaves = tileLeavesOf(thumb);
  return {
    width: img.width,
    height: img.height,
    phash: pHash(gray),
    thumb,
    color,
    tileLeaves,
    tileRoot: toHex(rootFromLeafHashes(tileLeaves)),
    gray,
    ms: performance.now() - t0,
  };
}

export const commit = (b: Uint8Array | Int8Array) => sha256Hex(new Uint8Array(b.buffer, b.byteOffset, b.byteLength));

export { buildTree };
