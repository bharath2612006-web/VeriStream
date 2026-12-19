// Small byte helpers shared by the crypto, Merkle and ledger modules.
import { sha256 as nobleSha256 } from "@noble/hashes/sha2.js";

export type Bytes = Uint8Array;

export const enc = new TextEncoder();

export function toHex(b: Bytes): string {
  let s = "";
  for (let i = 0; i < b.length; i++) s += b[i].toString(16).padStart(2, "0");
  return s;
}

export function fromHex(h: string): Bytes {
  if (h.length % 2 || /[^0-9a-f]/i.test(h)) throw new Error("Invalid hex");
  const out = new Uint8Array(h.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(h.substr(i * 2, 2), 16);
  return out;
}

export function toB64(b: Bytes): string {
  let s = "";
  const chunk = 0x8000;
  for (let i = 0; i < b.length; i += chunk) s += String.fromCharCode(...b.subarray(i, i + chunk));
  return btoa(s);
}

export function fromB64(s: string): Bytes {
  const bin = atob(s);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function concat(...parts: Bytes[]): Bytes {
  const n = parts.reduce((a, p) => a + p.length, 0);
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

export function equal(a: Bytes, b: Bytes): boolean {
  if (a.length !== b.length) return false;
  let d = 0;
  for (let i = 0; i < a.length; i++) d |= a[i] ^ b[i];
  return d === 0;
}

/** Synchronous SHA-256 (FIPS 180-4) via the audited @noble/hashes implementation. */
export function sha256(data: Bytes | string): Bytes {
  return nobleSha256(typeof data === "string" ? enc.encode(data) : data);
}

export const sha256Hex = (data: Bytes | string) => toHex(sha256(data));

/** Hash a large file: uses the browser's native WebCrypto when it exists. */
export async function sha256File(data: Bytes): Promise<string> {
  const subtle = globalThis.crypto?.subtle;
  if (subtle) {
    try {
      return toHex(new Uint8Array(await subtle.digest("SHA-256", data as BufferSource)));
    } catch {
      /* fall through to the pure JS implementation */
    }
  }
  return sha256Hex(data);
}

/**
 * Canonical JSON: object keys sorted, no whitespace, integers only.
 * Matches RFC 8785 (JCS) for the value types VeriStream signs, and the
 * Python backend's json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False).
 */
export function canonicalize(value: unknown): string {
  if (value === null || typeof value === "boolean" || typeof value === "string") return JSON.stringify(value);
  if (typeof value === "number") {
    if (!Number.isSafeInteger(value)) throw new Error("Signed documents may only contain integers");
    return String(value);
  }
  if (Array.isArray(value)) return "[" + value.map(canonicalize).join(",") + "]";
  if (typeof value === "object") {
    const obj = value as Record<string, unknown>;
    const keys = Object.keys(obj).filter((k) => obj[k] !== undefined).sort();
    return "{" + keys.map((k) => JSON.stringify(k) + ":" + canonicalize(obj[k])).join(",") + "}";
  }
  throw new Error("Unsupported value in canonical JSON");
}

export const canonicalBytes = (v: unknown) => enc.encode(canonicalize(v));

export function short(hex: string, n = 8): string {
  return hex.length <= n * 2 ? hex : hex.slice(0, n) + "…" + hex.slice(-4);
}
