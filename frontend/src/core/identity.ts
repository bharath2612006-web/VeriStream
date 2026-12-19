// Publisher identity: an Ed25519 key pair generated and kept in this browser.
// A production deployment would hold the key in a hardware-backed store (secure enclave, HSM, passkey).
import { toHex } from "./bytes";
import { generateKeyPair, keyId } from "./signing";

export interface Identity {
  name: string;
  publicKey: string; // hex
  secretKey: string; // hex seed, kept locally
  created: number;
}

const KEY = "veristream.identity.v1";
let memory: Identity | null = null;

export function loadIdentity(): Identity | null {
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) return JSON.parse(raw);
  } catch {
    /* storage unavailable */
  }
  return memory;
}

export function createIdentity(name: string): Identity {
  const kp = generateKeyPair();
  const id = { name: name.trim() || "Unnamed publisher", publicKey: toHex(kp.publicKey), secretKey: toHex(kp.secretKey), created: Date.now() };
  memory = id;
  try {
    localStorage.setItem(KEY, JSON.stringify(id));
  } catch {
    /* kept in memory for this visit */
  }
  return id;
}

export function forgetIdentity() {
  memory = null;
  try {
    localStorage.removeItem(KEY);
  } catch {
    /* ignore */
  }
}

export const identityKeyId = (id: Identity) => keyId(Uint8Array.from(id.publicKey.match(/../g)!.map((h) => parseInt(h, 16))));
