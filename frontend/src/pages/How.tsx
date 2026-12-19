import { useMemo, useState } from "react";
import { enc, sha256Hex, toHex, fromHex } from "../core/bytes";
import { generateKeyPair, sign, verify } from "../core/signing";
import { buildTree, inclusionProof, leafHash, rootFromLeafHashes, verifyInclusion } from "../core/merkle";
import { MerkleTree } from "../ui/components";

const FLOW = [
  ["Fingerprint", "The publisher's browser hashes the file (SHA-256), computes a perceptual hash, a 128×128 tile map and a 1280-d CNN embedding."],
  ["Sign", "Those fingerprints and the caption go into a manifest, serialised as canonical JSON and signed with the publisher's Ed25519 key."],
  ["Log", "The log checks the signature and every commitment, appends the entry as a Merkle leaf and signs the new tree head."],
  ["Match", "A verifier fingerprints any copy and searches the log: exact hash first, then nearest neighbours by embedding."],
  ["Prove", "The verifier checks the signature, the inclusion proof, the log's append-only history, and maps which tiles changed."],
];

const THREATS = [
  ["Someone edits a signed photo and reshares it", "The embedding still finds the original; tile comparison shows where it changed, and the verdict says modified."],
  ["Someone forges a credential for a fake photo", "Without the publisher's private key the Ed25519 signature fails. Brute-forcing a key takes about 2^128 operations."],
  ["The log operator deletes or edits an entry", "Clients hold signed tree heads. A consistency proof from the old head fails, and the signed head is evidence."],
  ["The log shows different users different histories", "Clients and witnesses compare (gossip) tree heads; two signed heads that are not consistent prove the split."],
  ["Someone re-registers a stolen photo under their name", "The log orders entries and timestamps them; the earlier signed entry wins, and both are public."],
  ["A sharing app strips all metadata", "Nothing is embedded in the file, so nothing can be stripped. Matching works from the pixels alone."],
];

export default function HowPage() {
  return (
    <>
      <section className="band">
        <div className="wrap">
          <div className="eyebrow">How it works</div>
          <h1>Cryptography proves who signed it. Machine learning finds it again.</h1>
          <p className="lead">
            Signatures alone are brittle: re-save a JPEG and the hash no longer matches. Detectors alone are guesswork: deepfake classifiers lose to the next generator. VeriStream
            combines a cryptographic hard binding with learned soft bindings, the same split the C2PA content-credentials standard makes, and adds a public log so nobody has to
            trust the database.
          </p>
        </div>
      </section>
      <section className="band tint">
        <div className="wrap">
          <div className="flow">
            {FLOW.map(([t, d]) => (
              <div key={t}>
                <b>{t}</b>
                <p>{d}</p>
              </div>
            ))}
          </div>
        </div>
      </section>
      <section className="band">
        <div className="wrap stack">
          <h2>Try the primitives</h2>
          <div className="grid g2" style={{ alignItems: "start" }}>
            <Avalanche />
            <Signature />
          </div>
          <MerkleDemo />
        </div>
      </section>
      <section className="band tint">
        <div className="wrap stack">
          <h2>Threat model</h2>
          <div className="card scroll">
            <table>
              <thead>
                <tr>
                  <th>Attack</th>
                  <th>What stops it</th>
                </tr>
              </thead>
              <tbody>
                {THREATS.map(([a, d]) => (
                  <tr key={a}>
                    <td style={{ fontWeight: 700, width: "38%" }}>{a}</td>
                    <td>{d}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="grid g2">
            <div className="card">
              <h3>What it does not claim</h3>
              <ul className="muted" style={{ paddingLeft: 20, marginBottom: 0 }}>
                <li>It cannot tell whether an unregistered image is fake. It confirms the ones a publisher stood behind.</li>
                <li>A signature proves which key signed, not that the scene was real. Trust in a key needs a policy, such as a newsroom publishing its key.</li>
                <li>Heavy edits (a new composition, a big rotation) can push a copy below the match threshold.</li>
                <li>The tile map is 16×16; edits smaller than about 1/32 of the image can hide in compression noise.</li>
                <li>Very similar photos of the same scene can exceed the threshold; the signature and tile check then decide.</li>
              </ul>
            </div>
            <div className="card">
              <h3>Built with</h3>
              <dl className="kv" style={{ marginTop: 10 }}>
                <dt>Signatures</dt>
                <dd>Ed25519 (RFC 8032), @noble/ed25519 in the browser, pyca/cryptography on the server</dd>
                <dt>Hashing</dt>
                <dd>SHA-256 (FIPS 180-4), WebCrypto and @noble/hashes</dd>
                <dt>Log</dt>
                <dd>RFC 9162 Merkle tree, inclusion and consistency proofs, signed tree heads</dd>
                <dt>Model</dt>
                <dd>MobileNetV2 (ImageNet) in TensorFlow.js, WebGL backend</dd>
                <dt>Vision</dt>
                <dd>DCT perceptual hash, area resampling, NCC alignment, robust residual thresholding</dd>
                <dt>App</dt>
                <dd>React and TypeScript (Vite), FastAPI with SQLite and NumPy, Docker</dd>
              </dl>
            </div>
          </div>
        </div>
      </section>
    </>
  );
}

function Avalanche() {
  const [text, setText] = useState("Photo by the city desk, 14 March");
  const h1 = sha256Hex(text);
  const h2 = sha256Hex(text + ".");
  const diff = useMemo(() => {
    const a = fromHex(h1),
      b = fromHex(h2);
    let d = 0;
    for (let i = 0; i < 32; i++) for (let x = a[i] ^ b[i]; x; x >>= 1) d += x & 1;
    return d;
  }, [h1, h2]);
  return (
    <div className="card stack">
      <h3>SHA-256 and the avalanche effect</h3>
      <label className="field">
        <span>Input</span>
        <input id="aval-input" type="text" value={text} onChange={(e) => setText(e.target.value)} />
      </label>
      <div>
        <p className="small muted">SHA-256(input)</p>
        <p className="mono small">{h1}</p>
      </div>
      <div>
        <p className="small muted">SHA-256(input + ".")</p>
        <p className="mono small">{h2}</p>
      </div>
      <p className="small">
        Adding one character flipped <b>{diff} of 256 bits</b> (about half, as a good hash should). That is why a hash proves exact identity, and why it cannot recognise a
        re-saved photo.
      </p>
    </div>
  );
}

function Signature() {
  const [kp] = useState(generateKeyPair);
  const [msg, setMsg] = useState("Caption: flooding on Main Street, 9:40");
  const [signed, setSigned] = useState<{ msg: string; sig: Uint8Array } | null>(null);
  const valid = signed ? verify(signed.sig, enc.encode(msg), kp.publicKey) : null;
  return (
    <div className="card stack">
      <h3>Ed25519: sign, then tamper</h3>
      <p className="small muted">
        A fresh key pair in your browser. Public key <span className="mono">{toHex(kp.publicKey).slice(0, 24)}…</span>
      </p>
      <label className="field">
        <span>Message</span>
        <input id="sig-input" type="text" value={msg} onChange={(e) => setMsg(e.target.value)} />
      </label>
      <div className="row">
        <button className="btn sm" onClick={() => setSigned({ msg, sig: sign(enc.encode(msg), kp.secretKey) })}>
          Sign this message
        </button>
        {signed && <span className={`pill ${valid ? "ok" : "bad"}`}>{valid ? "Signature valid" : "Signature INVALID: message changed"}</span>}
      </div>
      {signed && (
        <p className="mono small" style={{ color: "var(--ink2)" }}>
          sig = {toHex(signed.sig).slice(0, 64)}…
        </p>
      )}
      <p className="small">Sign it, then edit one character. Verification uses only the public key, so anyone can check, and only the private key holder can sign.</p>
    </div>
  );
}

function MerkleDemo() {
  const [n, setN] = useState(11);
  const [focus, setFocus] = useState(6);
  const leaves = useMemo(() => Array.from({ length: n }, (_, i) => leafHash(enc.encode(`credential ${i}`))), [n]);
  const tree = useMemo(() => buildTree(leaves), [leaves]);
  const f = Math.min(focus, n - 1);
  const proof = inclusionProof(leaves, f);
  const ok = verifyInclusion(f, n, leaves[f], proof, rootFromLeafHashes(leaves));
  return (
    <div className="card">
      <div className="card-head">
        <h3>Merkle inclusion proof</h3>
        <div className="row small">
          <label className="row" htmlFor="mk-n">
            Leaves
            <input id="mk-n" type="range" min={2} max={24} value={n} onChange={(e) => setN(+e.target.value)} />
            <b>{n}</b>
          </label>
          <label className="row" htmlFor="mk-f">
            Prove leaf
            <input id="mk-f" type="range" min={0} max={n - 1} value={f} onChange={(e) => setFocus(+e.target.value)} />
            <b>{f}</b>
          </label>
        </div>
      </div>
      <MerkleTree root={tree} focus={f} />
      <p className="small" style={{ marginTop: 10 }}>
        To prove leaf {f} is in a tree of {n}, the log sends only <b>{proof.length} hashes</b> (the yellow ones), not all {n} entries. Proof size grows with log₂(n): a billion
        entries need about 30. {ok ? "This proof verifies." : ""}
      </p>
    </div>
  );
}
