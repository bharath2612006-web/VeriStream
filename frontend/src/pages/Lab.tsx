import { useEffect, useMemo, useRef, useState } from "react";
import { useApp } from "../App";
import { LabRun, Pair, TRANSFORMS, pairs, pca2, retrieval, roc, runLab } from "../ml/lab";
import { MATCH_COSINE, MATCH_HAMMING } from "../core/pipeline";
import { MODEL_NAME } from "../ml/embedder";

const SOURCES = [
  ["astronaut.jpg", "Portrait"],
  ["rocket.jpg", "Launch pad"],
  ["coffee.jpg", "Coffee"],
  ["cat.jpg", "Cat"],
  ["hubble.jpg", "Deep field"],
  ["unregistered.jpg", "Retina scan"],
];

const C1 = "#257de0"; // CNN embedding
const C2 = "#f47230"; // perceptual hash

function useWidth<T extends HTMLElement>(): [React.RefObject<T>, number] {
  const ref = useRef<T>(null);
  const [w, setW] = useState(600);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(el.clientWidth || 600));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

export default function LabPage() {
  const { model } = useApp();
  const [run, setRun] = useState<LabRun | null>(null);
  const [prog, setProg] = useState<{ done: number; total: number; note: string } | null>(null);
  const [err, setErr] = useState("");

  async function start() {
    setErr("");
    setRun(null);
    try {
      const sources = await Promise.all(
        SOURCES.map(async ([name, label]) => ({ name, label, file: await (await fetch(new URL(`samples/${name}`, location.href).toString())).blob() })),
      );
      const r = await runLab(sources, (done, total, note) => setProg({ done, total, note }));
      setRun(r);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setProg(null);
    }
  }

  return (
    <>
      <section className="band">
        <div className="wrap split">
          <div>
            <div className="eyebrow">Model lab</div>
            <h1>Why a neural network, and not just a hash?</h1>
            <p className="lead">
              A cryptographic hash changes completely if one bit changes, so it cannot recognise a re-saved photo. A perceptual hash survives re-encoding but not crops or
              rotation. A convolutional network's embedding captures what the picture shows. This lab measures all three, live, on the sample images.
            </p>
          </div>
          <div className="card">
            <h3>Live evaluation</h3>
            <p className="muted small" style={{ marginTop: 6 }}>
              6 source images × {TRANSFORMS.length} edits = {6 * TRANSFORMS.length} variants, each compared with every original. Uses {MODEL_NAME} in this tab (about 30
              seconds).
            </p>
            <div className="row" style={{ marginTop: 16 }}>
              <button className="btn yellow" onClick={start} disabled={!model.ready || !!prog}>
                {prog ? <><span className="spinner" /> Running…</> : run ? "Run again" : "Run the evaluation"}
              </button>
              {!model.ready && <span className="muted small">Waiting for the model…</span>}
            </div>
            {prog && (
              <div style={{ marginTop: 16 }}>
                <div className="progress">
                  <i style={{ width: `${(prog.done / prog.total) * 100}%` }} />
                </div>
                <p className="muted small" style={{ marginTop: 6 }}>
                  {prog.done} / {prog.total} · {prog.note}
                </p>
              </div>
            )}
            {err && <div className="notice" style={{ marginTop: 12 }}>{err}</div>}
          </div>
        </div>
      </section>
      {run ? <Results run={run} /> : <Explainer />}
    </>
  );
}

function Explainer() {
  const rows = [
    ["SHA-256", "Cryptographic hash of the file's bytes", "Proves bit-for-bit identity. Any re-save changes every output bit (the avalanche effect).", "Exact original only"],
    ["pHash", "64-bit DCT perceptual hash", "Keeps the signs of the 63 lowest-frequency cosine coefficients of a 32×32 grey image. Robust to resizing and recompression.", "Breaks under crops, rotation, mirroring"],
    ["CNN embedding", "MobileNetV2, 1280-d", "Global-average-pooled features from a network trained on 1.2M ImageNet photos. Encodes shapes and objects, not pixels.", "Can match look-alikes; needs a threshold"],
  ];
  return (
    <section className="band tint">
      <div className="wrap grid g3">
        {rows.map(([t, s, d, w]) => (
          <div className="card" key={t}>
            <span className="pill">{s}</span>
            <h3 style={{ marginTop: 12 }}>{t}</h3>
            <p className="muted" style={{ marginTop: 8 }}>{d}</p>
            <p className="small" style={{ marginTop: 10 }}><b>Weakness:</b> {w}</p>
          </div>
        ))}
      </div>
    </section>
  );
}

function Results({ run }: { run: LabRun }) {
  const ps = useMemo(() => pairs(run), [run]);
  const rocCnn = useMemo(() => roc(ps.map((p) => ({ s: p.cos, y: p.positive }))), [ps]);
  const rocPh = useMemo(() => roc(ps.map((p) => ({ s: -p.ham, y: p.positive }))), [ps]);
  const ret = useMemo(() => ({ cnn: retrieval(run, "cnn"), phash: retrieval(run, "phash"), sha: retrieval(run, "sha") }), [run]);
  const total = (m: Map<string, { hit: number; n: number }>) => {
    let h = 0,
      n = 0;
    m.forEach((v) => {
      h += v.hit;
      n += v.n;
    });
    return h / (n || 1);
  };
  const pos = ps.filter((p) => p.positive),
    neg = ps.filter((p) => !p.positive);
  const tpr = pos.filter((p) => p.cos >= MATCH_COSINE || p.ham <= MATCH_HAMMING).length / pos.length;
  const fpr = neg.filter((p) => p.cos >= MATCH_COSINE || p.ham <= MATCH_HAMMING).length / neg.length;
  const maxNeg = Math.max(...neg.map((p) => p.cos));
  return (
    <>
      <section className="band tint" style={{ paddingTop: 32 }}>
        <div className="wrap stack">
          <h2>The network recognised {Math.round(total(ret.cnn) * 100)}% of edited copies; the cryptographic hash recognised {Math.round(total(ret.sha) * 100)}%</h2>
          <p className="muted">
            Measured just now on {run.items.length} images ({(run.ms / 1000).toFixed(1)} s). A small, illustrative set: treat the numbers as a demonstration of the method,
            not a benchmark.
          </p>
          <div className="figs">
            <div className="fig y">
              <b>{rocCnn.auc.toFixed(3)}</b>
              <span>ROC AUC, CNN embedding</span>
            </div>
            <div className="fig">
              <b>{rocPh.auc.toFixed(3)}</b>
              <span>ROC AUC, perceptual hash</span>
            </div>
            <div className="fig">
              <b>{(tpr * 100).toFixed(0)}%</b>
              <span>edited copies matched at the app's threshold</span>
            </div>
            <div className="fig">
              <b>{(fpr * 100).toFixed(1)}%</b>
              <span>false matches between different images (highest wrong cosine {maxNeg.toFixed(2)})</span>
            </div>
          </div>
        </div>
      </section>
      <section className="band">
        <div className="wrap stack">
          <div className="grid g2" style={{ alignItems: "start" }}>
            <div className="card">
              <div className="card-head">
                <h3>Top-1 retrieval by edit</h3>
                <span className="muted small">Is the closest original the right one? (of {run.sources.length})</span>
              </div>
              <div className="scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Edit</th>
                      <th>SHA-256</th>
                      <th>pHash</th>
                      <th>CNN</th>
                    </tr>
                  </thead>
                  <tbody>
                    {TRANSFORMS.map((t) => (
                      <tr key={t.id}>
                        <td style={{ fontWeight: 600 }}>{t.label}</td>
                        {(["sha", "phash", "cnn"] as const).map((m) => {
                          const v = ret[m].get(t.id)!;
                          const f = v.hit / v.n;
                          return (
                            <td key={m} style={{ minWidth: 92 }}>
                              <div className="row" style={{ gap: 8, flexWrap: "nowrap" }}>
                                <div className={`bar ${m === "cnn" ? "info" : m === "phash" ? "y" : ""}`} style={{ width: 44, flex: "none" }}>
                                  <i style={{ width: `${f * 100}%` }} />
                                </div>
                                <span className="mono">{v.hit}/{v.n}</span>
                              </div>
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
            <div className="card">
              <div className="card-head">
                <h3>ROC curves</h3>
                <span className="muted small">{ps.length} comparisons · {pos.length} same image</span>
              </div>
              <RocChart curves={[{ name: "CNN embedding", color: C1, ...rocCnn }, { name: "Perceptual hash", color: C2, ...rocPh }]} />
              <p className="muted small" style={{ marginTop: 8 }}>
                Each point is a threshold. Up and to the left is better: more true matches for fewer false ones. The diagonal is guessing.
              </p>
            </div>
          </div>
          <div className="card">
            <div className="card-head">
              <h3>Where the scores fall</h3>
              <div className="legend-row">
                <span><i style={{ background: C1 }} />Same image, edited</span>
                <span><i style={{ background: C2 }} />Different images</span>
              </div>
            </div>
            <Strip pairs={ps} kind="cos" threshold={MATCH_COSINE} />
            <Strip pairs={ps} kind="ham" threshold={1 - MATCH_HAMMING / 64} />
            <p className="muted small" style={{ marginTop: 8 }}>
              The app treats a copy as a match when cosine ≥ {MATCH_COSINE} or pHash distance ≤ {MATCH_HAMMING} bits, then confirms the match cryptographically and checks every tile.
              The gap between the two groups is the safety margin.
            </p>
          </div>
          <Scatter run={run} />
        </div>
      </section>
    </>
  );
}

function RocChart({ curves }: { curves: { name: string; color: string; pts: [number, number][]; auc: number }[] }) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const h = Math.min(320, w * 0.75);
  const m = { l: 40, r: 14, t: 10, b: 34 };
  const x = (v: number) => m.l + v * (w - m.l - m.r);
  const y = (v: number) => h - m.b - v * (h - m.t - m.b);
  return (
    <div ref={ref}>
      <svg className="chart" width={w} height={h} role="img" aria-label="ROC curves">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line className="axis" x1={x(0)} x2={x(1)} y1={y(t)} y2={y(t)} />
            <text x={m.l - 6} y={y(t) + 4} textAnchor="end">{t}</text>
            <text x={x(t)} y={h - m.b + 16} textAnchor="middle">{t}</text>
          </g>
        ))}
        <text x={x(0.5)} y={h - 2} textAnchor="middle">False match rate</text>
        <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} stroke="var(--ink3)" strokeDasharray="4 4" />
        {curves.map((c, i) => (
          <g key={c.name}>
            <path d={"M" + c.pts.map(([a, b]) => `${x(a)},${y(b)}`).join(" L")} fill="none" stroke={c.color} strokeWidth={2} />
            <text x={x(0.42)} y={y(0.28 - i * 0.12)} style={{ fill: "var(--ink)" }}>
              <tspan fill={c.color} style={{ fill: c.color }}>●</tspan> {c.name} · AUC {c.auc.toFixed(3)}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}

function Strip({ pairs, kind, threshold }: { pairs: Pair[]; kind: "cos" | "ham"; threshold: number }) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const h = 70;
  const m = { l: 130, r: 16 };
  const lo = kind === "cos" ? 0 : 0.3;
  const val = (p: Pair) => (kind === "cos" ? p.cos : 1 - p.ham / 64);
  const x = (v: number) => m.l + ((Math.max(lo, v) - lo) / (1 - lo)) * (w - m.l - m.r);
  const jitter = (i: number) => ((Math.sin(i * 91.7) + 1) / 2) * 16;
  return (
    <div ref={ref}>
      <svg className="chart" width={w} height={h} role="img" aria-label={kind === "cos" ? "Cosine similarity distribution" : "pHash similarity distribution"}>
        <text x={0} y={22} style={{ fill: "var(--ink)", fontWeight: 700 }}>{kind === "cos" ? "CNN cosine" : "pHash bits equal"}</text>
        <text x={0} y={38}>{kind === "cos" ? "0 to 1 shown" : "share of 64 bits"}</text>
        <line className="axis" x1={m.l} x2={w - m.r} y1={50} y2={50} />
        {[lo, (lo + 1) / 2, 1].map((t) => (
          <text key={t} x={x(t)} y={h - 4} textAnchor="middle">{t.toFixed(2)}</text>
        ))}
        {pairs.map((p, i) => (
          <circle key={i} cx={x(val(p))} cy={(p.positive ? 8 : 26) + jitter(i)} r={4} fill={p.positive ? C1 : C2} opacity={0.75} stroke="var(--bg)" strokeWidth={1}>
            <title>{`${p.positive ? "same image" : "different images"} · ${p.transform} · ${val(p).toFixed(3)}`}</title>
          </circle>
        ))}
        <line x1={x(threshold)} x2={x(threshold)} y1={2} y2={52} stroke="var(--ink)" strokeWidth={2} />
        <text x={x(threshold) + 5} y={10} style={{ fill: "var(--ink)" }}>threshold</text>
      </svg>
    </div>
  );
}

function Scatter({ run }: { run: LabRun }) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const [hl, setHl] = useState<number | null>(null);
  const pts = useMemo(() => pca2(run.items.map((i) => i.vector)), [run]);
  const h = Math.min(440, Math.max(300, w * 0.55));
  const xs = pts.map((p) => p[0]),
    ys = pts.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const pad = 30;
  const X = (v: number) => pad + ((v - x0) / (x1 - x0 || 1)) * (w - pad * 2);
  const Y = (v: number) => pad + ((v - y0) / (y1 - y0 || 1)) * (h - pad * 2);
  const centroids = run.sources.map((_, s) => {
    const own = pts.filter((_, i) => run.items[i].source === s);
    return [own.reduce((a, p) => a + p[0], 0) / own.length, own.reduce((a, p) => a + p[1], 0) / own.length];
  });
  return (
    <div className="card">
      <div className="card-head">
        <h3>The embedding space, flattened to 2-D</h3>
        <div className="row" style={{ gap: 6 }}>
          {run.sources.map((s, i) => (
            <button key={s.name} className="btn ghost sm" aria-pressed={hl === i} style={hl === i ? { background: "var(--ink)", color: "var(--bg)" } : undefined} onClick={() => setHl(hl === i ? null : i)}>
              {s.label}
            </button>
          ))}
        </div>
      </div>
      <div ref={ref}>
        <svg className="chart" width={w} height={h} role="img" aria-label="Embedding scatter plot">
          {run.items.map((it, i) => {
            const on = hl === null || hl === it.source;
            return (
              <g key={i}>
                {it.transform !== "original" && hl === it.source && <line x1={X(centroids[it.source][0])} y1={Y(centroids[it.source][1])} x2={X(pts[i][0])} y2={Y(pts[i][1])} stroke={C1} strokeOpacity={0.35} />}
                <circle
                  cx={X(pts[i][0])}
                  cy={Y(pts[i][1])}
                  r={it.transform === "original" ? 7 : 5}
                  fill={hl === it.source ? C1 : "var(--ink3)"}
                  opacity={on ? 0.9 : 0.18}
                  stroke="var(--bg)"
                  strokeWidth={2}
                  onMouseEnter={() => setHl(it.source)}
                >
                  <title>{`${run.sources[it.source].label} · ${it.transform === "original" ? "original" : TRANSFORMS.find((t) => t.id === it.transform)?.label}`}</title>
                </circle>
              </g>
            );
          })}
          {centroids.map((c, s) => (
            <text key={s} x={X(c[0])} y={Y(c[1]) - 12} textAnchor="middle" style={{ fill: "var(--ink)", fontWeight: 800, opacity: hl === null || hl === s ? 1 : 0.3 }}>
              {run.sources[s].label}
            </text>
          ))}
        </svg>
      </div>
      <p className="muted small" style={{ marginTop: 8 }}>
        Principal component analysis projects the 1280-dimensional vectors onto the two directions of greatest variance. Each source and its {TRANSFORMS.length} edited copies
        form a tight cluster, far from the other images: that separation is what makes nearest-neighbour search work.
      </p>
    </div>
  );
}
