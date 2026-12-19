import { ReactNode, useEffect, useRef, useState } from "react";
import type { Step } from "../core/pipeline";
import { TreeNode } from "../core/merkle";
import { toHex } from "../core/bytes";

export const Logo = () => (
  <svg viewBox="0 0 32 32" aria-hidden="true">
    <rect width="32" height="32" rx="9" fill="currentColor" />
    <path d="M8 10.5 16 23l8-12.5" fill="none" stroke="var(--bg)" strokeWidth="3.2" strokeLinecap="round" strokeLinejoin="round" />
    <circle cx="16" cy="9" r="2.4" fill="#ffd84a" />
  </svg>
);

export const Icon = {
  upload: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M12 16V4m0 0-4.5 4.5M12 4l4.5 4.5" />
      <path d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" />
    </svg>
  ),
  check: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="m5 12.5 4.5 4.5L19 7.5" />
    </svg>
  ),
  alert: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" aria-hidden="true">
      <path d="M12 7v6m0 4h.01" />
      <circle cx="12" cy="12" r="9.5" />
    </svg>
  ),
  question: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" aria-hidden="true">
      <path d="M9.2 9a3 3 0 1 1 4.3 2.7c-.9.4-1.5 1.2-1.5 2.2v.6M12 18h.01" />
    </svg>
  ),
  shield: (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" aria-hidden="true">
      <path d="M12 3 4.5 6v5.5c0 4.6 3.2 8.4 7.5 9.5 4.3-1.1 7.5-4.9 7.5-9.5V6L12 3Z" />
      <path d="m8.8 12 2.3 2.3 4.2-4.3" strokeLinecap="round" />
    </svg>
  ),
};

export function DropZone({ onFile, compact, label }: { onFile: (f: File) => void; compact?: boolean; label?: string }) {
  const [over, setOver] = useState(false);
  return (
    <label
      className={`drop${over ? " over" : ""}${compact ? " compact" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        const f = e.dataTransfer.files[0];
        if (f) onFile(f);
      }}
    >
      <input
        type="file"
        accept="image/jpeg,image/png,image/webp,image/gif,image/bmp"
        aria-label={label ?? "Choose an image"}
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) onFile(f);
          e.target.value = "";
        }}
      />
      <div>
        {Icon.upload}
        <div className="big">{label ?? "Drop an image to verify"}</div>
        <p className="muted small">JPEG, PNG or WebP · processed entirely in your browser, never uploaded</p>
      </div>
    </label>
  );
}

export function Hash({ value, n = 10 }: { value: string; n?: number }) {
  const [copied, setCopied] = useState(false);
  return (
    <span className="row" style={{ gap: 4, display: "inline-flex", flexWrap: "nowrap" }}>
      <span className="hash" title={value}>
        {value.length > n * 2 + 2 ? value.slice(0, n) + "…" + value.slice(-6) : value}
      </span>
      <button
        className="copy"
        onClick={async (e) => {
          e.preventDefault();
          try {
            await navigator.clipboard.writeText(value);
            setCopied(true);
            setTimeout(() => setCopied(false), 1200);
          } catch {
            /* clipboard blocked */
          }
        }}
      >
        {copied ? "Copied" : "Copy"}
      </button>
    </span>
  );
}

export function Steps({ steps, pending }: { steps: Step[]; pending?: string }) {
  return (
    <ol className="steps">
      {steps.map((s, i) => (
        <li key={i} className={s.status}>
          <div className="t">
            <span>{s.title}</span>
            {s.ms > 0 && <em>{s.ms < 1 ? "<1" : s.ms.toFixed(0)} ms</em>}
          </div>
          <div className="d">{s.detail}</div>
        </li>
      ))}
      {pending && (
        <li className="pending">
          <div className="t">
            <span>{pending}</span>
          </div>
        </li>
      )}
    </ol>
  );
}

export function Json({ value }: { value: unknown }) {
  const text = JSON.stringify(value, null, 2);
  const html = text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/("(?:\\.|[^"\\])*")(\s*:)?/g, (_, s, colon) => (colon ? `<span class="k">${s}</span>${colon}` : `<span class="s">${s}</span>`))
    .replace(/\b(-?\d+(?:\.\d+)?)\b(?![^<]*<\/span>)/g, '<span class="n">$1</span>');
  return <pre className="json" dangerouslySetInnerHTML={{ __html: html }} />;
}

export function CopyButton({ text, label = "Copy" }: { text: string; label?: string }) {
  const [done, setDone] = useState(false);
  return (
    <button
      className="btn ghost sm"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setDone(true);
          setTimeout(() => setDone(false), 1400);
        } catch {
          /* blocked */
        }
      }}
    >
      {done ? "Copied" : label}
    </button>
  );
}

export function Bar({ value, tone = "", label }: { value: number; tone?: string; label?: ReactNode }) {
  return (
    <div>
      {label && <div className="row small" style={{ justifyContent: "space-between", marginBottom: 5 }}>{label}</div>}
      <div className={`bar ${tone}`}>
        <i style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }} />
      </div>
    </div>
  );
}

/** Draws an RFC 9162 tree; highlights the audit path for `focus`. */
export function MerkleTree({ root, focus, proofLabel = true, maxLeaves = 32 }: { root: TreeNode; focus?: number; proofLabel?: boolean; maxLeaves?: number }) {
  const ref = useRef<SVGSVGElement>(null);
  const [w, setW] = useState(800);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(el.clientWidth || 800));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const n = root.hi - root.lo;
  if (n > maxLeaves) return <p className="muted small">Tree has {n} leaves; showing proofs only.</p>;
  const depth = (t: TreeNode): number => (t.left ? 1 + Math.max(depth(t.left), depth(t.right!)) : 0);
  const D = depth(root);
  const rowH = 54;
  const h = (D + 1) * rowH + 34;
  const pad = 16;
  const leafX = (i: number) => pad + ((i + 0.5) / n) * (w - pad * 2);
  const nodes: { x: number; y: number; t: TreeNode; level: number }[] = [];
  const edges: { x1: number; y1: number; x2: number; y2: number; path: boolean }[] = [];
  const onPath = (t: TreeNode) => focus !== undefined && focus >= t.lo && focus < t.hi;
  const sibling = new Set<TreeNode>();
  // Leaves sit on the bottom row regardless of their depth.
  const walkLeaves = (t: TreeNode, level: number): { x: number; y: number } => {
    const y = t.left ? 18 + level * rowH : 18 + D * rowH;
    if (!t.left) {
      const x = leafX(t.lo);
      nodes.push({ x, y, t, level: D });
      return { x, y };
    }
    const a = walkLeaves(t.left, level + 1);
    const b = walkLeaves(t.right!, level + 1);
    const x = (a.x + b.x) / 2;
    edges.push({ x1: x, y1: y, x2: a.x, y2: a.y, path: onPath(t.left) });
    edges.push({ x1: x, y1: y, x2: b.x, y2: b.y, path: onPath(t.right!) });
    if (onPath(t)) sibling.add(onPath(t.left) ? t.right! : t.left);
    nodes.push({ x, y, t, level });
    return { x, y };
  };
  walkLeaves(root, 0);
  const r = Math.max(5, Math.min(11, (w / n) * 0.28));
  return (
    <svg ref={ref} className="tree" viewBox={`0 0 ${w} ${h}`} role="img" aria-label="Merkle tree">
      {edges.map((e, i) => (
        <path key={i} className={`edge${e.path ? " path" : ""}`} d={`M${e.x1},${e.y1} C${e.x1},${(e.y1 + e.y2) / 2} ${e.x2},${(e.y1 + e.y2) / 2} ${e.x2},${e.y2}`} />
      ))}
      {nodes.map((nd, i) => {
        const isRoot = nd.t === root;
        const cls = isRoot ? "root" : onPath(nd.t) ? "path" : sibling.has(nd.t) ? "sib" : !nd.t.left ? "leaf" : "";
        return (
          <g key={i}>
            <title>{`${nd.t.left ? `node [${nd.t.lo}, ${nd.t.hi})` : `leaf ${nd.t.lo}`}\n${toHex(nd.t.hash)}`}</title>
            <circle className={`node ${cls}${!nd.t.left ? " leaf" : ""}`} cx={nd.x} cy={nd.y} r={isRoot ? r + 3 : r} />
            {!nd.t.left && n <= 20 && (
              <text x={nd.x} y={nd.y + r + 13} textAnchor="middle">
                {nd.t.lo}
              </text>
            )}
            {isRoot && (
              <text x={nd.x + r + 8} y={nd.y + 4}>
                root {toHex(nd.t.hash).slice(0, 12)}…
              </text>
            )}
          </g>
        );
      })}
      {proofLabel && focus !== undefined && (
        <g className="legend" transform={`translate(${pad},${h - 8})`}>
          <circle className="node path" cx="5" cy="-4" r="5" />
          <text x="14" y="0">recomputed by the verifier</text>
          <circle className="node sib" cx="190" cy="-4" r="5" />
          <text x="199" y="0">supplied in the proof</text>
        </g>
      )}
    </svg>
  );
}

export function useHash(): [string, (h: string) => void] {
  const get = () => location.hash.replace(/^#/, "") || "verify";
  const [h, setH] = useState(get);
  useEffect(() => {
    const on = () => {
      setH(get());
      window.scrollTo({ top: 0 });
    };
    addEventListener("hashchange", on);
    return () => removeEventListener("hashchange", on);
  }, []);
  return [h, (v: string) => (location.hash = v)];
}

export function fmtTime(ms: number) {
  return new Date(ms).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}
