import { useState } from "react";
import { useApp } from "../App";
import { createIdentity, forgetIdentity, identityKeyId } from "../core/identity";
import { PublishResult, Step, publish } from "../core/pipeline";
import { CopyButton, DropZone, Hash, Json, Steps, fmtTime } from "../ui/components";

export default function PublishPage() {
  const { ledger, identity, setIdentity, model, bump } = useApp();
  const [name, setName] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState("");
  const [claim, setClaim] = useState({ title: "", caption: "", creator: "", source: "" });
  const [steps, setSteps] = useState<Step[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [done, setDone] = useState<PublishResult | null>(null);

  function pick(f: File) {
    setFile(f);
    if (url) URL.revokeObjectURL(url);
    setUrl(URL.createObjectURL(f));
    setDone(null);
    setSteps([]);
    setError("");
    if (!claim.title) setClaim((c) => ({ ...c, title: f.name.replace(/\.[^.]+$/, "").replace(/[-_]+/g, " ") }));
  }

  async function go() {
    if (!file || !identity || !ledger) return;
    setBusy(true);
    setError("");
    setSteps([]);
    try {
      const r = await publish(
        file,
        { title: claim.title.trim() || file.name, caption: claim.caption.trim(), creator: claim.creator.trim() || identity.name, source: claim.source.trim() || "Original capture" },
        identity,
        ledger,
        (s) => setSteps((p) => [...p, s]),
      );
      setDone(r);
      bump();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <section className="band">
        <div className="wrap">
          <div className="eyebrow">Publish</div>
          <h1>Sign an image before it leaves your hands</h1>
          <p className="lead">
            Your browser hashes the file, computes its fingerprints, signs a manifest with your private key and appends it to the public transparency log. The image itself is
            never uploaded: the log only receives hashes, a 1280-number embedding, a tiny thumbnail and a preview.
          </p>
        </div>
      </section>

      <section className="band tint" style={{ paddingTop: 36 }}>
        <div className="wrap grid pubgrid">
          <div className="card">
            <div className="card-head">
              <h3>1 · Publisher key</h3>
              {identity && <span className="pill ok">Ready</span>}
            </div>
            {identity ? (
              <div className="stack">
                <dl className="kv">
                  <dt>Name</dt>
                  <dd>{identity.name}</dd>
                  <dt>Key ID</dt>
                  <dd>
                    <Hash value={identityKeyId(identity)} n={8} />
                  </dd>
                  <dt>Public key</dt>
                  <dd>
                    <Hash value={identity.publicKey} n={8} />
                  </dd>
                  <dt>Created</dt>
                  <dd>{fmtTime(identity.created)}</dd>
                </dl>
                <p className="muted small">
                  An Ed25519 key pair generated in this browser. The 32-byte private key stays here; anyone can check your signatures with the public key.
                </p>
                <button
                  className="btn ghost sm"
                  onClick={() => {
                    forgetIdentity();
                    setIdentity(null);
                  }}
                >
                  Discard this key
                </button>
              </div>
            ) : (
              <form
                className="stack"
                onSubmit={(e) => {
                  e.preventDefault();
                  setIdentity(createIdentity(name));
                }}
              >
                <label className="field">
                  <span>Publisher name</span>
                  <input id="pub-name" type="text" value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Campus Daily photo desk" maxLength={60} />
                </label>
                <button className="btn" type="submit">
                  Generate Ed25519 key pair
                </button>
                <p className="muted small">In production this key would live in a hardware security module, a phone's secure enclave, or a camera's signing chip.</p>
              </form>
            )}
          </div>

          <div className="card">
            <div className="card-head">
              <h3>2 · Image and claim</h3>
            </div>
            <div className="grid g2" style={{ alignItems: "start" }}>
              <div>{url ? <div className="frame"><img src={url} alt="Selected" /></div> : <DropZone onFile={pick} compact label="Choose an image" />}
                {url && <button className="btn ghost sm" style={{ marginTop: 10 }} onClick={() => { setFile(null); setUrl(""); setDone(null); }}>Choose another</button>}
              </div>
              <div className="stack">
                <label className="field">
                  <span>Title</span>
                  <input id="claim-title" type="text" value={claim.title} onChange={(e) => setClaim({ ...claim, title: e.target.value })} maxLength={120} />
                </label>
                <label className="field">
                  <span>Caption</span>
                  <textarea id="claim-caption" value={claim.caption} onChange={(e) => setClaim({ ...claim, caption: e.target.value })} maxLength={400} placeholder="Who, what, where, when" />
                </label>
                <div className="grid g2" style={{ gap: 12 }}>
                  <label className="field">
                    <span>Creator</span>
                    <input id="claim-creator" type="text" value={claim.creator} onChange={(e) => setClaim({ ...claim, creator: e.target.value })} maxLength={80} />
                  </label>
                  <label className="field">
                    <span>Source</span>
                    <input id="claim-source" type="text" value={claim.source} onChange={(e) => setClaim({ ...claim, source: e.target.value })} maxLength={80} placeholder="Camera, scan…" />
                  </label>
                </div>
              </div>
            </div>
            <hr className="sep" />
            <div className="row" style={{ justifyContent: "space-between" }}>
              <span className="muted small">
                {!identity ? "Create a publisher key first." : !file ? "Choose an image to sign." : !model.ready ? "Waiting for the model to load…" : "Ready to sign and log."}
              </span>
              <button className="btn yellow" disabled={!identity || !file || !model.ready || busy || !ledger} onClick={go}>
                {busy ? <><span className="spinner" /> Signing…</> : "Sign and publish"}
              </button>
            </div>
            {error && <div className="notice" style={{ marginTop: 14 }}><b>Rejected.</b> {error}</div>}
            {(busy || steps.length > 0) && (
              <div style={{ marginTop: 18 }}>
                <Steps steps={steps} pending={busy ? "Working" : undefined} />
              </div>
            )}
          </div>
        </div>
      </section>

      {done && (
        <section className="band">
          <div className="wrap stack">
            <div className="verdict original">
              <div className="icon">✓</div>
              <div>
                <h2>Published as log entry #{done.record.index}</h2>
                <p>
                  Anyone can now verify this image, or any copy of it, against your signature. Try sending a screenshot or a cropped version through the Verify page.
                </p>
              </div>
              <div className="figure">
                <b>{done.sth.tree_size}</b>
                <span>entries in the log</span>
              </div>
            </div>
            <div className="grid g2">
              <div className="card">
                <div className="card-head">
                  <h3>Signed manifest</h3>
                  <CopyButton text={JSON.stringify({ manifest: done.record.manifest, signature: done.record.entry.signature }, null, 2)} label="Copy credential" />
                </div>
                <Json value={done.record.manifest} />
                <p className="muted small" style={{ marginTop: 10 }}>
                  Signature (Ed25519, base64): <span className="mono">{done.record.entry.signature}</span>
                </p>
              </div>
              <div className="card">
                <div className="card-head">
                  <h3>Log receipt</h3>
                  <a className="btn ghost sm" href="#log">Open the log</a>
                </div>
                <dl className="kv">
                  <dt>Entry</dt>
                  <dd>#{done.record.index}</dd>
                  <dt>Manifest hash</dt>
                  <dd><Hash value={done.record.entry.manifest_sha256} /></dd>
                  <dt>Tree size</dt>
                  <dd>{done.sth.tree_size}</dd>
                  <dt>Root hash</dt>
                  <dd><Hash value={done.sth.root_hash} /></dd>
                  <dt>Log key</dt>
                  <dd><Hash value={done.sth.log_key} /></dd>
                  <dt>Audit path</dt>
                  <dd>{done.proof.length} hashes</dd>
                </dl>
                <p className="muted small" style={{ marginTop: 14 }}>
                  The signed tree head is the log's promise. If the operator ever deletes or edits your entry, every client that saw this head can prove it.
                </p>
              </div>
            </div>
          </div>
        </section>
      )}
    </>
  );
}
