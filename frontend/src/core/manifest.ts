// The signed content credential (a "manifest", in C2PA terms) and the transparency log records around it.
import { canonicalBytes, fromB64, fromHex, sha256Hex, toB64, toHex } from "./bytes";
import { keyId, sign, verify } from "./signing";

export interface Manifest {
  v: 1;
  type: "veristream/manifest";
  asset: { sha256: string; mime: string; bytes: number; width: number; height: number; name: string };
  fingerprints: {
    phash: string;
    embedding: { model: string; dim: number; sha256: string };
    tiles: { grid: number; thumb: number; root: string };
    color_sha256: string;
    preview_sha256: string;
  };
  claim: { title: string; caption: string; creator: string; created_at: string; source: string };
  publisher: { name: string; key: string };
}

/** Public, non-secret data the log stores next to each manifest. Every field is committed to by the manifest. */
export interface Features {
  embedding: string; // base64 int8[1280]
  thumb: string; // base64 uint8[128*128]
  color: string; // base64 uint8[32*32*3]
  preview: string; // base64 JPEG bytes (small display copy)
}

/** The exact bytes hashed into the log as a leaf. Small on purpose: the manifest is referenced by hash. */
export interface LogEntry {
  v: 1;
  manifest_sha256: string;
  signature: string; // base64 Ed25519 over canonical(manifest)
  key: string; // publisher public key, hex
  logged_at: number; // ms since epoch, assigned by the log
}

export interface SignedTreeHead {
  tree_size: number;
  root_hash: string;
  timestamp: number;
  log_key: string; // hex public key of the log operator
  signature: string; // base64 Ed25519 over canonical({log_key, root_hash, timestamp, tree_size})
}

export interface LedgerRecord {
  index: number;
  entry: LogEntry;
  manifest: Manifest;
  features: Features;
}

export const manifestHash = (m: Manifest) => sha256Hex(canonicalBytes(m));
export const entryBytes = (e: LogEntry) => canonicalBytes(e);

export function signManifest(m: Manifest, secretKey: Uint8Array): string {
  return toB64(sign(canonicalBytes(m), secretKey));
}

export function verifyManifest(m: Manifest, signatureB64: string): boolean {
  try {
    return verify(fromB64(signatureB64), canonicalBytes(m), fromHex(m.publisher.key));
  } catch {
    return false;
  }
}

export const sthMessage = (s: Omit<SignedTreeHead, "signature">) =>
  canonicalBytes({ log_key: s.log_key, root_hash: s.root_hash, timestamp: s.timestamp, tree_size: s.tree_size });

export function verifySTH(s: SignedTreeHead, trustedLogKey?: string): boolean {
  if (trustedLogKey && trustedLogKey !== s.log_key) return false;
  try {
    return verify(fromB64(s.signature), sthMessage(s), fromHex(s.log_key));
  } catch {
    return false;
  }
}

export function signSTH(s: Omit<SignedTreeHead, "signature">, secretKey: Uint8Array): SignedTreeHead {
  return { ...s, signature: toB64(sign(sthMessage(s), secretKey)) };
}

export { keyId, toHex };
