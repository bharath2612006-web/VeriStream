import { ReactNode, useEffect, useRef, useState } from "react";
import { MATCH_COSINE, VerifyResult } from "../core/pipeline";
import { GRID } from "../core/imaging";
import { Localization } from "../core/localize";
import { entryBytes } from "../core/manifest";
import { leafHash } from "../core/merkle";
import { toHex } from "../core/bytes";
import { jpegDataUrl } from "../core/media";
import { Credential, LIST_NAME } from "../core/c2pa";
import { Outcome, outcome } from "../core/outcome";
import { Bar, Hash, Icon, Steps, fmtTime } from "./components";

const TONE_ICON = { ok: Icon.check, bad: Icon.alert, warn: Icon.alert, none: Icon.question };

export function Verdict({ o, children }: { o: Outcome; children?: ReactNode }) {
  return (
    <div className={`verdict ${o.tone}`} role="status">
      <div className="icon">{TONE_ICON[o.tone]}</div>
      <div>
        <h2>{o.headline}</h2>
        <p>{o.summary}</p>
      </div>
      {children}
    </div>
  );
}

export function Report({ r, cred, credError, copyUrl }: { r: VerifyResult; cred: Credential | null; credError: string; copyUrl: string }) {
  const [view, setView] = useState<"copy" | "original">("copy");
  const [show, setShow] = useState(true);
  const m = r.record?.manifest;
  const o = outcome(r, cred);
  const edits = r.verdict === "modified" ? r.localization!.regions.length : 0;
  return (
    <>
      <Verdict o={o} />
      <div className="result">
        <div>
          {r.record && (
            <div className="card-head">
              <div className="tabs" role="group" aria-label="Which image to show">
                <button aria-pressed={view === "copy"} onClick={() => setView("copy")}>Your copy</button>
                <button aria-pressed={view === "original"} onClick={() => setView("original")}>Published original</button>
              </div>
              {edits > 0 && (
                <label className="row small check">
                  <input id="show-diff" type="checkbox" checked={show} onChange={(e) => setShow(e.target.checked)} /> Mark the changes
                </label>
              )}
            </div>
          )}
          {view === "original" && r.record ? (
            <Overlay src={jpegDataUrl(r.record.features.preview)} loc={show ? r.localization : undefined} frame="original" />
          ) : (
            <Overlay src={copyUrl} loc={show ? r.localization : undefined} frame="copy" />
          )}
          {(edits > 0 || r.localization?.alignment.cropped) && (
            <div className="legend-row" style={{ marginTop: 10 }}>
              {edits > 0 && show && <span><i style={{ background: "rgba(220,40,30,.55)" }} />Changed since publication</span>}
              {r.localization?.alignment.cropped && view === "original" && <span><i style={{ background: "#ffd84a" }} />The part your copy shows</span>}
            </div>
          )}
        </div>
        <dl className="answers">
          <dt>Who published it?</dt>
          <dd>
            <b>{o.who}</b>
            <span>{o.whoDetail}</span>
          </dd>
          <dt>Has it been changed?</dt>
          <dd>
            <b>{o.changed}</b>
            {r.transforms.length || edits ? (
              <ul>
                {edits > 0 && r.localization!.regions.slice(0, 4).map((g, i) => <li key={i}>Edited {place(g.x + g.w / 2, g.y + g.h / 2)}</li>)}
                {r.transforms.map((t) => <li key={t}>{t}</li>)}
              </ul>
            ) : (
              <span>{o.changedDetail}</span>
            )}
          </dd>
          <dt>Can you rely on this?</dt>
          <dd>
            <b>{o.rely}</b>
            <span>{o.relyDetail}</span>
          </dd>
        </dl>
      </div>

      <div className="evidence">
        <h3>The evidence</h3>
        {cred && (
          <Fold title="Signature inside the file" note={cred.status === "trusted" ? "Signer confirmed" : cred.status === "tampered" ? "Failed" : "Signer not confirmed"} open={!r.record}>
            <CredentialFacts c={cred} />
          </Fold>
        )}
        {credError && <div className="notice"><div><b>The signature inside this file could not be read.</b> {credError}</div></div>}
        {r.record && m && (
          <Fold title="Publisher's record" note={`Log entry #${r.record.index}`}>
            <dl className="kv">
              <dt>Title</dt>
              <dd>{m.claim.title}</dd>
              <dt>Caption</dt>
              <dd>{m.claim.caption}</dd>
              <dt>Creator</dt>
              <dd>{m.claim.creator}</dd>
              <dt>Source</dt>
              <dd>{m.claim.source}</dd>
              <dt>Publisher</dt>
              <dd>{m.publisher.name}</dd>
              <dt>Publisher key</dt>
              <dd><Hash value={m.publisher.key} /></dd>
              <dt>Signed</dt>
              <dd>{fmtTime(Date.parse(m.claim.created_at))}</dd>
              <dt>Original file</dt>
              <dd>{m.asset.width}×{m.asset.height}, {(m.asset.bytes / 1024).toFixed(0)} KB</dd>
              <dt>SHA-256</dt>
              <dd><Hash value={m.asset.sha256} /></dd>
            </dl>
          </Fold>
        )}
        {r.checks && (
          <Fold title="Signature and public log" note="Cryptography">
            <Checks r={r} />
            <ProofCard r={r} />
          </Fold>
        )}
        <Fold title="How the image was recognised" note="Machine learning">
          <MlCard r={r} />
        </Fold>
        {r.localization && (
          <Fold title="Tile-by-tile comparison" note={`${GRID}×${GRID} tiles`}>
            <TileGrid loc={r.localization} />
          </Fold>
        )}
        <Fold title="Every step, with timings" note={`${r.steps.length} steps`}>
          <Steps steps={r.steps} />
        </Fold>
      </div>
    </>
  );
}

const place = (x: number, y: number) => {
  const v = y < 0.34 ? "top" : y > 0.66 ? "bottom" : "middle";
  const h = x < 0.34 ? "left" : x > 0.66 ? "right" : "centre";
  return v === "middle" && h === "centre" ? "in the centre" : v === "middle" ? `on the ${h} side` : `at the ${v} ${h}`;
};

export function Fold({ title, note, open, children }: { title: string; note?: string; open?: boolean; children: ReactNode }) {
  return (
    <details className="fold" open={open}>
      <summary>
        <span>{title}</span>
        {note && <em>{note}</em>}
      </summary>
      <div className="fold-body">{children}</div>
    </details>
  );
}

export function CredentialFacts({ c }: { c: Credential }) {
  return (
    <>
      <dl className="kv">
        <dt>Signed by</dt>
        <dd>{c.signer}</dd>
        <dt>Trust list</dt>
        <dd>{c.list ? LIST_NAME[c.list] : "Not on the lists VeriStream checks"}</dd>
        {c.creator && <><dt>Creator</dt><dd>{c.creator}</dd></>}
        {c.signedAt && <><dt>Signed on</dt><dd>{fmtTime(Date.parse(c.signedAt))}</dd></>}
        {c.tool && <><dt>Signed with</dt><dd>{c.tool}</dd></>}
        {c.actions.length > 0 && <><dt>Recorded history</dt><dd>{c.actions.join(", ")}</dd></>}
        {c.aiGenerated && <><dt>AI</dt><dd>The signer states that AI was used to generate this image</dd></>}
        <dt>Certificate</dt>
        <dd>{c.certificate} ({c.algorithm})</dd>
        {c.codes.length > 0 && <><dt>Validator notes</dt><dd className="mono">{c.codes.join(", ")}</dd></>}
      </dl>
    </>
  );
}

function Checks({ r }: { r: VerifyResult }) {
  const c = r.checks!;
  const items: [boolean | null, string, string][] = [
    [c.signature, "Ed25519 signature is valid", "The manifest was signed by the private key matching the publisher's public key, and not one byte has changed since."],
    [!c.commitments, "Fingerprints match their commitments", c.commitments ?? "SHA-256 of the stored embedding, colour map and preview, and the Merkle root of all 256 tiles, equal what the signature covers."],
    [c.sth, "Tree head is signed by the log", `Tree size ${r.sth!.tree_size}, root ${r.sth!.root_hash.slice(0, 16)}…`],
    [c.inclusion, "Entry is provably in the log", `An audit path of ${r.proof!.length} hashes rebuilds the signed root from this entry.`],
    [
      c.consistency.checked ? c.consistency.ok : null,
      c.consistency.checked ? "Log is append-only since your last visit" : "Append-only check starts on your next visit",
      c.consistency.checked
        ? `Consistency proof from tree size ${c.consistency.from} to ${c.consistency.to}: nothing earlier was edited or removed.`
        : "This browser has now saved the tree head. Next time it will demand proof that the log only grew.",
    ],
  ];
  return (
    <div className="part">
      <div className="card-head">
        <h3>Cryptographic checks</h3>
        <span className={`pill ${items.every((i) => i[0] !== false) ? "ok" : "bad"}`}>{items.filter((i) => i[0]).length} of {items.length} passed</span>
      </div>
      <ul className="checks">
        {items.map(([ok, t, d]) => (
          <li key={t}>
            <span className={`mark ${ok === null ? "na" : ok ? "ok" : "bad"}`}>{ok === null ? "–" : ok ? "✓" : "✕"}</span>
            <div>
              <b>{t}</b>
              <span>{d}</span>
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}

function MlCard({ r }: { r: VerifyResult }) {
  const e = r.analysis.emb;
  return (
    <div className="part">
      <div className="card-head">
        <h3>What the model saw</h3>
        <span className="pill info">MobileNetV2 · 1280-d</span>
      </div>
      <p className="muted small" style={{ marginBottom: 12 }}>
        ImageNet labels from the same network whose penultimate layer becomes the embedding. Similar pictures land close together in that space.
      </p>
      <div className="stack">
        {e.labels.slice(0, 3).map((l) => (
          <Bar key={l.label} value={l.p} tone="info" label={<><span>{l.label}</span><span className="mono">{(l.p * 100).toFixed(1)}%</span></>} />
        ))}
      </div>
      <hr className="sep" />
      <h3 style={{ fontSize: 15, marginBottom: 10 }}>Nearest credentials in the log</h3>
      <div className="stack">
        {r.candidates.slice(0, 4).map((c) => (
          <Bar
            key={c.index}
            value={Math.max(0, c.cosine)}
            tone={c.cosine >= MATCH_COSINE ? "ok" : ""}
            label={
              <>
                <span>
                  Entry #{c.index} · pHash distance {c.hamming}/64
                </span>
                <span className="mono">cos {c.cosine.toFixed(3)}</span>
              </>
            }
          />
        ))}
        {!r.candidates.length && <p className="muted small">The log is empty.</p>}
      </div>
      <p className="muted small" style={{ marginTop: 12 }}>
        Match threshold: cosine ≥ {MATCH_COSINE} or pHash distance ≤ 10. Chosen in the Model lab, where you can re-run the evaluation.
      </p>
    </div>
  );
}

function TileGrid({ loc }: { loc: Localization }) {
  const valid = Array.from(loc.scores).filter((v) => !Number.isNaN(v));
  const max = Math.max(...valid, 1);
  return (
    <div className="part">
      <div className="card-head">
        <h3>Tile residuals</h3>
        <span className="pill">{GRID}×{GRID} tiles</span>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: `repeat(${GRID}, 1fr)`, gap: 2, maxWidth: 360 }}>
        {Array.from(loc.scores).map((s, i) => (
          <div
            key={i}
            title={Number.isNaN(s) ? "outside the copy" : `tile ${i}: residual ${s.toFixed(1)}`}
            style={{
              aspectRatio: "1",
              borderRadius: 2,
              background: Number.isNaN(s) ? "var(--bg3)" : loc.changed[i] ? `rgba(220,40,30,${0.45 + 0.55 * Math.min(1, s / max)})` : `rgba(16,120,80,${0.12 + 0.4 * (s / max)})`,
            }}
          />
        ))}
      </div>
      <p className="muted small" style={{ marginTop: 12 }}>
        Each tile compares your copy, aligned into the original's frame (correlation {loc.alignment.ncc.toFixed(3)}), with the signed 128×128 thumbnail after removing global
        brightness and contrast (gain {loc.gain.toFixed(2)}, offset {loc.offset.toFixed(1)}). Red tiles exceed a robust threshold (median + 6 × MAD).
      </p>
    </div>
  );
}

function ProofCard({ r }: { r: VerifyResult }) {
  if (!r.record || !r.proof || !r.sth) return null;
  const leaf = toHex(leafHash(entryBytes(r.record.entry)));
  return (
    <div className="part">
      <div className="card-head">
        <h3>Inclusion proof, step by step</h3>
        <span className="pill">RFC 9162</span>
      </div>
      <p className="muted small" style={{ marginBottom: 12 }}>
        The log hands over {r.proof.length} sibling hashes. Your browser hashes upward from this entry's leaf and must land exactly on the root the log signed. Forging this
        would mean finding a SHA-256 collision.
      </p>
      <ol className="steps">
        <li className="info">
          <div className="t">Leaf = SHA-256(0x00 ‖ entry)</div>
          <div className="d">{leaf}</div>
        </li>
        {r.proof.map((p, i) => (
          <li key={i} className="info">
            <div className="t">Combine with sibling {i + 1}: SHA-256(0x01 ‖ left ‖ right)</div>
            <div className="d">{p}</div>
          </li>
        ))}
        <li className={r.checks?.inclusion ? "ok" : "fail"}>
          <div className="t">Signed root (tree size {r.sth.tree_size})</div>
          <div className="d">{r.sth.root_hash}</div>
        </li>
      </ol>
    </div>
  );
}

/** Image with the localization drawn on top, in either the copy's or the original's frame. */
export function Overlay({ src, loc, frame }: { src: string; loc?: Localization; frame: "copy" | "original" }) {
  const img = useRef<HTMLImageElement>(null);
  const cv = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const draw = () => {
      const c = cv.current,
        im = img.current;
      if (!c || !im || !im.naturalWidth) return;
      const W = (c.width = im.clientWidth * devicePixelRatio);
      const H = (c.height = im.clientHeight * devicePixelRatio);
      const ctx = c.getContext("2d")!;
      ctx.clearRect(0, 0, W, H);
      if (!loc) return;
      const b = loc.alignment.box;
      const map = (u: number, v: number) => (frame === "copy" ? [((u - b.x) / b.w) * W, ((v - b.y) / b.h) * H] : [u * W, v * H]);
      ctx.fillStyle = "rgba(220,40,30,0.42)";
      for (let i = 0; i < loc.changed.length; i++) {
        if (!loc.changed[i]) continue;
        const tx = i % GRID,
          ty = Math.floor(i / GRID);
        const [x0, y0] = map(tx / GRID, ty / GRID);
        const [x1, y1] = map((tx + 1) / GRID, (ty + 1) / GRID);
        ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      }
      ctx.strokeStyle = "rgba(200,30,20,0.95)";
      ctx.lineWidth = 2.5 * devicePixelRatio;
      for (const g of loc.regions) {
        const [x0, y0] = map(g.x, g.y);
        const [x1, y1] = map(g.x + g.w, g.y + g.h);
        ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      }
      if (frame === "original" && loc.alignment.cropped) {
        ctx.setLineDash([8 * devicePixelRatio, 6 * devicePixelRatio]);
        ctx.strokeStyle = "#ffd84a";
        ctx.lineWidth = 3 * devicePixelRatio;
        ctx.strokeRect(b.x * W, b.y * H, b.w * W, b.h * H);
      }
    };
    draw();
    const ro = new ResizeObserver(draw);
    if (img.current) ro.observe(img.current);
    img.current?.addEventListener("load", draw);
    return () => ro.disconnect();
  }, [src, loc, frame]);
  return (
    <div className="frame">
      <img ref={img} src={src} alt={frame === "copy" ? "Your copy" : "Signed original"} />
      <canvas ref={cv} className="overlay" />
    </div>
  );
}

