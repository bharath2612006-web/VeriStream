// Merkle trees exactly as specified by RFC 9162 (Certificate Transparency v2), section 2.1.
// The same functions back the transparency log and the per-image tile commitments.
import { Bytes, concat, equal, sha256 } from "./bytes";

const LEAF = new Uint8Array([0]);
const NODE = new Uint8Array([1]);

/** Domain separated hashes stop a leaf from being passed off as an inner node (second preimage attack). */
export const leafHash = (data: Bytes) => sha256(concat(LEAF, data));
export const nodeHash = (l: Bytes, r: Bytes) => sha256(concat(NODE, l, r));

/** Largest power of two strictly smaller than n (n > 1). */
export function splitPoint(n: number): number {
  let k = 1;
  while (k * 2 < n) k *= 2;
  return k;
}

/** MTH(D[n]) computed over already hashed leaves. */
export function rootFromLeafHashes(leaves: Bytes[]): Bytes {
  if (leaves.length === 0) return sha256(new Uint8Array());
  if (leaves.length === 1) return leaves[0];
  const k = splitPoint(leaves.length);
  return nodeHash(rootFromLeafHashes(leaves.slice(0, k)), rootFromLeafHashes(leaves.slice(k)));
}

/** PATH(m, D[n]): the audit path proving leaf m is in the tree of these leaves. */
export function inclusionProof(leaves: Bytes[], m: number): Bytes[] {
  if (m < 0 || m >= leaves.length) throw new Error("Leaf index out of range");
  if (leaves.length === 1) return [];
  const k = splitPoint(leaves.length);
  return m < k
    ? [...inclusionProof(leaves.slice(0, k), m), rootFromLeafHashes(leaves.slice(k))]
    : [...inclusionProof(leaves.slice(k), m - k), rootFromLeafHashes(leaves.slice(0, k))];
}

/** RFC 9162 2.1.3.2: recompute the root from a leaf hash and its audit path. */
export function rootFromInclusionProof(index: number, size: number, leaf: Bytes, proof: Bytes[]): Bytes | null {
  if (index >= size) return null;
  let fn = index;
  let sn = size - 1;
  let r = leaf;
  for (const p of proof) {
    if (sn === 0) return null;
    if (fn % 2 === 1 || fn === sn) {
      r = nodeHash(p, r);
      if (fn % 2 === 0) {
        while (fn % 2 === 0 && fn !== 0) {
          fn = Math.floor(fn / 2);
          sn = Math.floor(sn / 2);
        }
      }
    } else {
      r = nodeHash(r, p);
    }
    fn = Math.floor(fn / 2);
    sn = Math.floor(sn / 2);
  }
  return sn === 0 ? r : null;
}

export function verifyInclusion(index: number, size: number, leaf: Bytes, proof: Bytes[], root: Bytes): boolean {
  const r = rootFromInclusionProof(index, size, leaf, proof);
  return !!r && equal(r, root);
}

function subproof(m: number, leaves: Bytes[], complete: boolean): Bytes[] {
  const n = leaves.length;
  if (m === n) return complete ? [] : [rootFromLeafHashes(leaves)];
  const k = splitPoint(n);
  return m <= k
    ? [...subproof(m, leaves.slice(0, k), complete), rootFromLeafHashes(leaves.slice(k))]
    : [...subproof(m - k, leaves.slice(k), false), rootFromLeafHashes(leaves.slice(0, k))];
}

/** PROOF(m, D[n]): proves the first m leaves are an unchanged prefix of the n-leaf tree. */
export function consistencyProof(leaves: Bytes[], m: number): Bytes[] {
  if (m <= 0 || m > leaves.length) throw new Error("Invalid old tree size");
  return subproof(m, leaves, true);
}

const isPow2 = (n: number) => n > 0 && (n & (n - 1)) === 0;

/** RFC 9162 2.1.4.2: check that the log only appended between two signed tree heads. */
export function verifyConsistency(first: number, second: number, firstRoot: Bytes, secondRoot: Bytes, proof: Bytes[]): boolean {
  if (first > second || first < 1) return false;
  if (first === second) return proof.length === 0 && equal(firstRoot, secondRoot);
  const path = isPow2(first) ? [firstRoot, ...proof] : [...proof];
  if (path.length === 0) return false;
  let fn = first - 1;
  let sn = second - 1;
  while (fn % 2 === 1) {
    fn = Math.floor(fn / 2);
    sn = Math.floor(sn / 2);
  }
  let fr = path[0];
  let sr = path[0];
  for (const c of path.slice(1)) {
    if (sn === 0) return false;
    if (fn % 2 === 1 || fn === sn) {
      fr = nodeHash(c, fr);
      sr = nodeHash(c, sr);
      if (fn % 2 === 0) {
        while (fn % 2 === 0 && fn !== 0) {
          fn = Math.floor(fn / 2);
          sn = Math.floor(sn / 2);
        }
      }
    } else {
      sr = nodeHash(sr, c);
    }
    fn = Math.floor(fn / 2);
    sn = Math.floor(sn / 2);
  }
  return sn === 0 && equal(fr, firstRoot) && equal(sr, secondRoot);
}

/** Tree shape for drawing: left balanced, as RFC 9162 builds it. */
export interface TreeNode {
  hash: Bytes;
  lo: number; // first leaf index covered
  hi: number; // one past the last leaf index covered
  left?: TreeNode;
  right?: TreeNode;
}

export function buildTree(leaves: Bytes[], offset = 0): TreeNode {
  if (leaves.length === 1) return { hash: leaves[0], lo: offset, hi: offset + 1 };
  const k = splitPoint(leaves.length);
  const left = buildTree(leaves.slice(0, k), offset);
  const right = buildTree(leaves.slice(k), offset + k);
  return { hash: nodeHash(left.hash, right.hash), lo: offset, hi: offset + leaves.length, left, right };
}
