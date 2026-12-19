import { describe, expect, it } from "vitest";
import { writeFileSync, mkdirSync } from "node:fs";
import { enc, toHex, canonicalize, fromHex } from "../src/core/bytes";
import { consistencyProof, inclusionProof, leafHash, rootFromLeafHashes, verifyConsistency, verifyInclusion } from "../src/core/merkle";
import { keyPairFromSeed, sign, verify } from "../src/core/signing";

const leaves = (n: number) => Array.from({ length: n }, (_, i) => leafHash(enc.encode(`entry-${i}`)));

describe("RFC 9162 Merkle tree", () => {
  it("matches the RFC 6962 empty and single-leaf roots", () => {
    expect(toHex(rootFromLeafHashes([]))).toBe("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    expect(toHex(leafHash(new Uint8Array()))).toBe("6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d");
  });

  it("proves and verifies every inclusion for trees of 1..33 leaves", () => {
    for (let n = 1; n <= 33; n++) {
      const l = leaves(n);
      const root = rootFromLeafHashes(l);
      for (let m = 0; m < n; m++) {
        const p = inclusionProof(l, m);
        expect(verifyInclusion(m, n, l[m], p, root)).toBe(true);
        expect(verifyInclusion(m, n, leafHash(enc.encode("forged")), p, root)).toBe(false);
        if (n > 1) expect(verifyInclusion((m + 1) % n, n, l[m], p, root)).toBe(m === (m + 1) % n);
      }
    }
  });

  it("proves and verifies every consistency for trees of 1..33 leaves", () => {
    for (let n = 1; n <= 33; n++) {
      const l = leaves(n);
      for (let m = 1; m <= n; m++) {
        const p = consistencyProof(l, m);
        const r1 = rootFromLeafHashes(l.slice(0, m));
        const r2 = rootFromLeafHashes(l);
        expect(verifyConsistency(m, n, r1, r2, p)).toBe(true);
        // A log that rewrote history (changed leaf 0) cannot produce a valid proof.
        if (m < n) {
          const forged = [leafHash(enc.encode("rewritten")), ...l.slice(1)];
          expect(verifyConsistency(m, n, r1, rootFromLeafHashes(forged), p)).toBe(false);
        }
      }
    }
  });

  it("writes shared vectors for the Python backend", () => {
    const l = leaves(13);
    const seed = fromHex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"); // RFC 8032 test 1
    const kp = keyPairFromSeed(seed);
    const doc = { b: [3, 2, 1], a: "Zürich", n: 42, nested: { z: true, y: null } };
    const msg = enc.encode(canonicalize(doc));
    const sig = sign(msg, kp.secretKey);
    expect(verify(sig, msg, kp.publicKey)).toBe(true);
    expect(toHex(kp.publicKey)).toBe("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a");
    const vectors = {
      leaves: l.map(toHex),
      root: toHex(rootFromLeafHashes(l)),
      inclusion: [0, 5, 12].map((m) => ({ index: m, proof: inclusionProof(l, m).map(toHex) })),
      consistency: [1, 4, 7, 13].map((m) => ({ first: m, first_root: toHex(rootFromLeafHashes(l.slice(0, m))), proof: consistencyProof(l, m).map(toHex) })),
      canonical: { doc, text: canonicalize(doc) },
      ed25519: { seed: toHex(seed), public: toHex(kp.publicKey), signature: toHex(sig) },
    };
    mkdirSync(new URL("../../backend/tests", import.meta.url).pathname, { recursive: true });
    writeFileSync(new URL("../../backend/tests/vectors.json", import.meta.url).pathname, JSON.stringify(vectors, null, 1));
  });
});
