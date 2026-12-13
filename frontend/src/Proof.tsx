import React, { useEffect, useState } from "react";
type Node = { side: string; hash: string };
function raw(hex: string) {
  return Uint8Array.from(hex.match(/../g) || [], (x) => parseInt(x, 16));
}
export function Proof({
  leaf,
  path,
  root,
  showSimulation = true,
}: {
  leaf: string;
  path: Node[];
  root: string;
  showSimulation?: boolean;
}) {
  const [tamper, set] = useState(false),
    [matches, show] = useState<boolean | null>(null);
  useEffect(() => {
    let live = true;
    show(null);
    async function check() {
      let current = tamper
        ? (leaf[0] === "0" ? "1" : "0") + leaf.slice(1)
        : leaf;
      for (const n of path) {
        const pair = n.side === "left" ? n.hash + current : current + n.hash;
        const bytes = await crypto.subtle.digest("SHA-256", raw("01" + pair));
        current = Array.from(new Uint8Array(bytes), (v) =>
          v.toString(16).padStart(2, "0"),
        ).join("");
      }
      if (live) show(current === root);
    }
    check().catch(() => {
      if (live) show(null);
    });
    return () => {
      live = false;
    };
  }, [leaf, path, root, tamper]);
  return (
    <section className="proof">
      <h3>Inclusion proof</h3>
      <ol>
        {[leaf, ...path.map((n) => n.hash), root].map((hash, i) => (
          <li key={i}>
            <small>
              {i === 0
                ? "Selected leaf"
                : i === path.length + 1
                  ? "Signed root"
                  : path[i - 1].side + " sibling"}
            </small>
            <details>
              <summary>{hash.slice(0, 20)}…</summary>
              <code>{hash}</code>
            </details>
          </li>
        ))}
      </ol>
      {showSimulation && (
        <button aria-pressed={tamper} onClick={() => set(!tamper)}>
          {tamper ? "Restore original leaf" : "Simulate leaf tampering"}
        </button>
      )}
      <p aria-live="polite">
        {matches === null
          ? "Checking proof…"
          : matches
            ? "Proof matches the signed root."
            : "Verification failed after simulated tampering."}
      </p>
    </section>
  );
}
