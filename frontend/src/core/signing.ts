// Ed25519 (RFC 8032) signatures via @noble/ed25519, an audited pure TypeScript implementation.
import * as ed from "@noble/ed25519";
import { sha512 } from "@noble/hashes/sha2.js";
import { Bytes, fromB64, fromHex, sha256Hex, toB64, toHex } from "./bytes";

ed.hashes.sha512 = sha512;

export interface KeyPair {
  secretKey: Bytes; // 32 byte seed. Never leaves the browser.
  publicKey: Bytes; // 32 byte compressed Edwards point
}

export function generateKeyPair(): KeyPair {
  const { secretKey, publicKey } = ed.keygen();
  return { secretKey, publicKey };
}

export function keyPairFromSeed(seed: Bytes): KeyPair {
  return { secretKey: seed, publicKey: ed.getPublicKey(seed) };
}

export const sign = (message: Bytes, secretKey: Bytes): Bytes => ed.sign(message, secretKey);

export function verify(signature: Bytes, message: Bytes, publicKey: Bytes): boolean {
  try {
    return ed.verify(signature, message, publicKey);
  } catch {
    return false;
  }
}

/** Key ID: first 16 bytes of SHA-256 over the raw public key, shown as hex. */
export const keyId = (publicKey: Bytes) => sha256Hex(publicKey).slice(0, 32);

export const pubToHex = toHex;
export const pubFromHex = fromHex;
export const sigToB64 = toB64;
export const sigFromB64 = fromB64;
