import { useEffect, useRef, useState } from "react";
import { useApp } from "../App";
import { Step, VerifyResult, verifyFile, MATCH_COSINE } from "../core/pipeline";
import { GRID } from "../core/imaging";
import { Localization } from "../core/localize";
import { entryBytes } from "../core/manifest";
import { leafHash } from "../core/merkle";
import { toHex } from "../core/bytes";
import { jpegDataUrl } from "../core/media";
import { Bar, DropZone, Hash, Icon, Steps, fmtTime } from "../ui/components";

export const SAMPLES = [
  { file: "astronaut-edited.jpg", title: "Portrait", note: "Edited copy" },
  { file: "rocket-edited.jpg", title: "Launch pad", note: "Edited copy" },
  { file: "coffee-edited.jpg", title: "Espresso", note: "Edited copy" },
  { file: "coffee-shared.jpg", title: "Espresso", note: "Sent through a chat app" },
  { file: "cat-cropped.jpg", title: "Cat", note: "Cropped and recompressed" },
  { file: "hubble.jpg", title: "Deep field", note: "Original file" },
  { file: "unregistered.jpg", title: "Retina scan", note: "Never published" },
];

export async function sampleFile(name: string): Promise<File> {
  const res = await fetch(new URL(`samples/${name}`, location.href).toString());
  if (!res.ok) throw new Error("Sample not found");
  return new File([await res.blob()], name, { type: "image/jpeg" });
}

export default function VerifyPage() {
  const { ledger, model } = useApp();
  const [steps, setSteps] = useState<Step[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<VerifyResult | null>(null);
  const [copyUrl, setCopyUrl] = useState("");
  const top = useRef<HTMLDivElement>(null);

  async function run(file: File) {
    if (!ledger) return;
    setBusy(true);
    setError("");
    setResult(null);
    setSteps([]);
    if (copyUrl) URL.revokeObjectURL(copyUrl);
    setCopyUrl(URL.createObjectURL(file));
    setTimeout(() => top.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 50);
    try {
      const r = await verifyFile(file, ledger, (s) => setSteps((p) => [...p, s]));
      setResult(r);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const ready = !!ledger && (model.ready || !!model.error);
  const pending = busy ? (steps.length === 0 ? "Hashing the file" : steps.length < 4 ? (model.ready ? "Running the model" : "Waiting for the model") : "Checking the transparency log") : undefined;

  return (
    <>
      <section className="band">
        <div className="wrap split">
          <div>
            <div className="eyebrow">{Icon.shield} Media provenance for the share-button era</div>
            <h1>Is this the photo they actually published?</h1>
            <p className="lead">
              VeriStream checks any image against content credentials that publishers sign when they release it. It recognises the picture even after it has been
              compressed, resized or cropped, proves the record was never quietly rewritten, and shows exactly which parts of the image were changed.
            </p>
            <div style={{ marginTop: 26 }}>
              {ready ? (
                <DropZone onFile={run} compact />
              ) : (
                <div className="drop compact">
                  <div>
                    <span className="spinner" />
                    <p className="muted small" style={{ marginTop: 10 }}>Loading the model and the log…</p>
                  </div>
                </div>
              )}
            </div>
            <p className="small muted" style={{ marginTop: 12 }}>
              Or <a href="#publish">sign your own image</a> first, then verify an edited copy of it.
            </p>
          </div>
          <HeroVisual />
        </div>
      </section>

      <section className="band tint" style={{ paddingTop: 28, paddingBottom: 28 }}>
        <div className="wrap">
          <div className="row" style={{ justifyContent: "space-between", marginBottom: 14 }}>
            <h3>Try a sample</h3>
            <span className="muted small">The originals were signed by a demo publisher. These are the copies that circulate afterwards.</span>
          </div>
          <div className="samples">
            {SAMPLES.map((s) => (
              <button key={s.file} className="sample" disabled={!ready || busy} onClick={async () => run(await sampleFile(s.file))}>
                <img src={`samples/${s.file}`} alt="" loading="lazy" />
                <div>
                  <b>{s.title}</b>
                  <small>{s.note}</small>
                </div>
              </button>
            ))}
          </div>
        </div>
      </section>

      <div ref={top} />
      {(busy || result || error) && (
        <section className="band">
          <div className="wrap stack">
            {error && <div className="notice"><b>Could not verify.</b> {error}</div>}
            {result ? <Report r={result} copyUrl={copyUrl} /> : busy && <div className="card"><Steps steps={steps} pending={pending} /></div>}
          </div>
        </section>
      )}
    </>
  );
}

function HeroVisual() {
  return (
    <div className="hero-vis" aria-hidden="true">
      <div className="hv-photo">
        <img src="samples/astronaut-edited.jpg" alt="" />
        <span className="hv-box" style={{ left: "68.75%", top: "0%", width: "25%", height: "50%" }} />
      </div>
      <div className="hv-card hv-verdict">
        <span className="mark-bad">!</span>
        <div>
          <b>Modified copy of a signed original</b>
          <small>Object removed in the highlighted area</small>
        </div>
      </div>
      <div className="hv-card hv-checks">
        <div><i className="ok">✓</i> Ed25519 signature valid</div>
        <div><i className="ok">✓</i> In transparency log, entry #0</div>
        <div><i className="ok">✓</i> CNN similarity 0.93</div>
      </div>
      <div className="hv-fig">
        <b>12%</b>
        <span>of the image altered</span>
      </div>
    </div>
  );
}

function VerdictIcon({ kind }: { kind: VerifyResult["verdict"] }) {
  return <div className="icon">{kind === "original" || kind === "reencoded" ? Icon.check : kind === "unknown" ? Icon.question : Icon.alert}</div>;
}

export function Report({ r, copyUrl }: { r: VerifyResult; copyUrl: string }) {
  const [show, setShow] = useState(true);
  const m = r.record?.manifest;
  const fig =
    r.verdict === "modified" && r.localization
      ? { v: `${(r.localization.changedFraction * 100).toFixed(1)}%`, l: "of the image altered" }
      : r.match
        ? { v: r.match.cosine.toFixed(3), l: "visual similarity" }
        : { v: r.candidates[0] ? r.candidates[0].cosine.toFixed(2) : "—", l: "closest match" };
  return (
    <>
      <div className={`verdict ${r.verdict}`}>
        <VerdictIcon kind={r.verdict} />
        <div>
          <h2>{r.headline}</h2>
          <p>{r.summary}</p>
        </div>
        <div className="figure">
          <b>{fig.v}</b>
          <span>{fig.l}</span>
        </div>
      </div>

      {r.record && (
        <div className="card">
          <div className="card-head">
            <h3>What you have vs. what was signed</h3>
            {r.localization && (
              <label className="row small" style={{ gap: 8, cursor: "pointer" }}>
                <input type="checkbox" checked={show} onChange={(e) => setShow(e.target.checked)} /> Highlight differences
              </label>
            )}
          </div>
          <div className="compare">
            <div>
              <p className="frame-label">
                <span>Your copy</span>
                <span className="muted">
                  {r.analysis.raster.width}×{r.analysis.raster.height} · {(r.analysis.file.size / 1024).toFixed(0)} KB
                </span>
              </p>
              <Overlay src={copyUrl} loc={show ? r.localization : undefined} frame="copy" />
            </div>
            <div>
              <p className="frame-label">
                <span>Signed original (preview from the log)</span>
                <span className="muted">
                  {m!.asset.width}×{m!.asset.height} · {(m!.asset.bytes / 1024).toFixed(0)} KB
                </span>
              </p>
              <Overlay src={jpegDataUrl(r.record.features.preview)} loc={show ? r.localization : undefined} frame="original" />
            </div>
          </div>
          {r.localization && (
            <div className="legend-row" style={{ marginTop: 12 }}>
              <span><i style={{ background: "rgba(220,40,30,.55)" }} />Tiles that do not match the signed tiles</span>
              {r.localization.alignment.cropped && <span><i style={{ background: "#ffd84a" }} />Area your copy was cropped from</span>}
            </div>
          )}
          {r.transforms.length > 0 && (
            <>
              <hr className="sep" />
              <h3 style={{ marginBottom: 8 }}>Changes detected</h3>
              <ul style={{ margin: 0, paddingLeft: 20 }}>
                {r.verdict === "modified" &&
                  r.localization!.regions.slice(0, 4).map((g, i) => (
                    <li key={"r" + i}>
                      Local edit {i + 1}: {g.tiles} tile{g.tiles > 1 ? "s" : ""} around {Math.round((g.x + g.w / 2) * 100)}% across, {Math.round((g.y + g.h / 2) * 100)}% down
                    </li>
                  ))}
                {r.transforms.map((t) => (
                  <li key={t}>{t}</li>
                ))}
              </ul>
            </>
          )}
        </div>
      )}

      <div className="grid g2">
        {r.record && m ? (
          <div className="card">
            <div className="card-head">
              <h3>Content credential</h3>
              <span className="pill">Log entry #{r.record.index}</span>
            </div>
            <dl className="kv">
              <dt>Title</dt>
              <dd>{m.claim.title}</dd>
              <dt>Caption</dt>
              <dd style={{ fontWeight: 500 }}>{m.claim.caption}</dd>
              <dt>Creator</dt>
              <dd>{m.claim.creator}</dd>
              <dt>Source</dt>
              <dd>{m.claim.source}</dd>
              <dt>Publisher</dt>
              <dd>{m.publisher.name}</dd>
              <dt>Publisher key</dt>
              <dd>
                <Hash value={m.publisher.key} />
              </dd>
              <dt>Signed</dt>
              <dd>{fmtTime(Date.parse(m.claim.created_at))}</dd>
              <dt>Logged</dt>
              <dd>{fmtTime(r.record.entry.logged_at)}</dd>
              <dt>Original SHA-256</dt>
              <dd>
                <Hash value={m.asset.sha256} />
              </dd>
            </dl>
            <p className="muted small" style={{ marginTop: 14 }}>
              The publisher name is self-declared in this demo. Trust comes from the key: a newsroom would publish its key fingerprint, or have it certified.
            </p>
          </div>
        ) : (
          <div className="card">
            <h3>What this means</h3>
            <p className="muted" style={{ marginTop: 8 }}>
              No publisher has registered this image, and nothing in the log looks like it (closest visual similarity{" "}
              {r.candidates[0] ? r.candidates[0].cosine.toFixed(2) : "n/a"}, threshold {MATCH_COSINE}). Provenance systems cannot call an image fake; they can only
              confirm the ones someone stood behind. Treat this one as unverified, and look for the original source.
            </p>
          </div>
        )}
        {r.checks ? <Checks r={r} /> : <MlCard r={r} />}
      </div>

      {r.checks && (
        <div className="grid g2">
          <MlCard r={r} />
          {r.localization ? <TileGrid loc={r.localization} /> : <ProofCard r={r} />}
        </div>
      )}
      {r.checks && r.localization && <ProofCard r={r} />}

      <div className="card">
        <div className="card-head">
          <h3>Pipeline trace</h3>
          <span className="muted small">Everything ran in this browser tab</span>
        </div>
        <Steps steps={r.steps} />
      </div>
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
    <div className="card">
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
    <div className="card">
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
    <div className="card">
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
    <div className="card">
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
function Overlay({ src, loc, frame }: { src: string; loc?: Localization; frame: "copy" | "original" }) {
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

export { fmtTime };
