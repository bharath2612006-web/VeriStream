import { useEffect, useMemo, useState } from "react";
import { useApp } from "../App";
import { LedgerRecord, SignedTreeHead, entryBytes, verifySTH } from "../core/manifest";
import { buildTree, consistencyProof, leafHash, rootFromLeafHashes, verifyConsistency, verifyInclusion } from "../core/merkle";
import { Bytes, enc, fromHex, toHex } from "../core/bytes";
import { witness } from "../core/pipeline";
import { jpegDataUrl } from "../core/media";
import { Hash, Json, MerkleTree, fmtTime } from "../ui/components";

export default function LogPage() {
  const { ledger, version } = useApp();
  const [records, setRecords] = useState<LedgerRecord[]>([]);
  const [sth, setSth] = useState<SignedTreeHead | null>(null);
  const [sel, setSel] = useState<number | undefined>(undefined);
  const [proof, setProof] = useState<string[]>([]);
  const [wit, setWit] = useState<Awaited<ReturnType<typeof witness>> | null>(null);

  useEffect(() => {
    if (!ledger) return;
    (async () => {
      const head = await ledger.head();
      setSth(head);
      setWit(await witness(ledger, head));
      const all: LedgerRecord[] = [];
      for (let off = 0; off < head.tree_size; off += 200) all.push(...(await ledger.list(off, 200)));
      setRecords(all);
    })();
  }, [ledger, version]);

  useEffect(() => {
    if (ledger && sth && sel !== undefined) ledger.inclusion(sel, sth.tree_size).then(setProof);
  }, [sel, sth, ledger]);

  const leaves = useMemo(() => records.map((r) => leafHash(entryBytes(r.entry))), [records]);
  const tree = useMemo(() => (leaves.length ? buildTree(leaves) : null), [leaves]);
  const rootOk = sth && leaves.length === sth.tree_size && toHex(rootFromLeafHashes(leaves)) === sth.root_hash;
  const record = sel !== undefined ? records[sel] : undefined;
  const inclusionOk = record && sth && verifyInclusion(sel!, sth.tree_size, leaves[sel!], proof.map(fromHex), fromHex(sth.root_hash));

  return (
    <>
      <section className="band">
        <div className="wrap">
          <div className="eyebrow">Transparency log</div>
          <h1>A public record that cannot be quietly rewritten</h1>
          <p className="lead">
            Every credential is a leaf in an append-only Merkle tree, built exactly as Certificate Transparency builds the logs that keep the web's HTTPS certificates honest
            (RFC 9162). The operator signs each tree head. Clients keep the last head they saw and demand a consistency proof that the log only grew.
          </p>
        </div>
      </section>

      <section className="band tint" style={{ paddingTop: 32 }}>
        <div className="wrap stack">
          {sth && (
            <div className="figs">
              <div className="fig y">
                <b>{sth.tree_size}</b>
                <span>entries in the log</span>
              </div>
              <div className="fig">
                <b style={{ fontSize: 18, fontFamily: "var(--mono)" }}>{sth.root_hash.slice(0, 16)}…</b>
                <span>current root hash</span>
              </div>
              <div className="fig">
                <b style={{ color: verifySTH(sth) ? "var(--ok)" : "var(--bad)" }}>{verifySTH(sth) ? "Valid" : "Invalid"}</b>
                <span>tree head signature (Ed25519)</span>
              </div>
              <div className="fig">
                <b style={{ color: wit?.checked ? (wit.ok ? "var(--ok)" : "var(--bad)") : undefined }}>{wit?.checked ? (wit.ok ? "Proven" : "Violated") : "Saved"}</b>
                <span>{wit?.checked ? `append-only since size ${wit.from}` : "first visit: tree head remembered"}</span>
              </div>
            </div>
          )}
          {ledger?.mode === "browser" && (
            <div className="notice info">
              <b>Hosted demo.</b> This copy runs the whole log inside your browser, with its own log key. Run the FastAPI service (see the README) for a shared log that many
              clients audit together.
            </div>
          )}

          <div className="card">
            <div className="card-head">
              <h3>The tree</h3>
              <span className="muted small">{sel === undefined ? "Select an entry to see its audit path" : `Audit path for entry #${sel}`}</span>
            </div>
            {tree ? <MerkleTree root={tree} focus={sel} /> : <p className="muted">The log is empty.</p>}
            <p className="muted small" style={{ marginTop: 8 }}>
              Recomputed here from the entries: {rootOk ? "matches the signed root." : "loading…"} RFC 9162 trees are left-balanced, so the right edge can be shallower.
            </p>
          </div>

          <div className={`grid ${record ? "loggrid" : ""}`}>
            <div className="card scroll">
              <table>
                <thead>
                  <tr>
                    <th>#</th>
                    <th></th>
                    <th>Title</th>
                    <th>Publisher</th>
                    <th>Logged</th>
                    <th>Leaf hash</th>
                  </tr>
                </thead>
                <tbody>
                  {records.map((r, i) => (
                    <tr key={i} className={`click${sel === i ? " sel" : ""}`} onClick={() => setSel(sel === i ? undefined : i)}>
                      <td>{i}</td>
                      <td>
                        <img className="th" src={jpegDataUrl(r.features.preview)} alt="" />
                      </td>
                      <td style={{ fontWeight: 700 }}>{r.manifest.claim.title}</td>
                      <td>{r.manifest.publisher.name}</td>
                      <td className="small muted">{fmtTime(r.entry.logged_at)}</td>
                      <td>
                        <span className="hash">{toHex(leaves[i] ?? new Uint8Array()).slice(0, 12)}…</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {record && (
              <div className="card stack">
                <div className="card-head" style={{ marginBottom: 0 }}>
                  <h3>Entry #{sel}</h3>
                  <span className={`pill ${inclusionOk ? "ok" : "bad"}`}>{inclusionOk ? "Inclusion verified" : "Checking…"}</span>
                </div>
                <img src={jpegDataUrl(record.features.preview)} alt="" style={{ width: "100%", borderRadius: 10 }} />
                <h3 style={{ fontSize: 15 }}>Leaf contents (what is hashed into the tree)</h3>
                <Json value={record.entry} />
                <details className="more">
                  <summary>Signed manifest</summary>
                  <Json value={record.manifest} />
                </details>
                <h3 style={{ fontSize: 15 }}>Audit path ({proof.length} hashes)</h3>
                <div className="stack" style={{ gap: 4 }}>
                  {proof.map((p, i) => (
                    <div key={i}>
                      <Hash value={p} n={14} />
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </section>

      <TamperDemo leaves={leaves} />
    </>
  );
}

/** Shows why a log operator cannot rewrite history once a client has seen a tree head. */
function TamperDemo({ leaves }: { leaves: Bytes[] }) {
  const [target, setTarget] = useState(0);
  const [ran, setRan] = useState<null | { honest: boolean; forged: boolean; m: number; n: number }>(null);
  const n = leaves.length;
  const m = Math.max(1, n - 2);
  if (n < 3) return null;
  function run() {
    const old = leaves.slice(0, m);
    const oldRoot = rootFromLeafHashes(old);
    // The honest log appends two entries.
    const grown = [...leaves];
    const honestProof = consistencyProof(grown, m);
    const honest = verifyConsistency(m, n, oldRoot, rootFromLeafHashes(grown), honestProof);
    // The dishonest log edits an old entry, then tries to pass off its new tree as an extension.
    const forgedLeaves = [...grown];
    forgedLeaves[target] = leafHash(enc.encode("a quietly edited credential"));
    const forgedProof = consistencyProof(forgedLeaves, m);
    const forged = verifyConsistency(m, n, oldRoot, rootFromLeafHashes(forgedLeaves), forgedProof);
    setRan({ honest, forged, m, n });
  }
  return (
    <section className="band dark">
      <div className="wrap split">
        <div>
          <div className="eyebrow">Try to cheat</div>
          <h2>What if the log operator edits an old entry?</h2>
          <p className="lead">
            Pick an entry. We simulate a dishonest operator who rewrites it, then asks your browser to accept the new tree. Your browser still holds the old tree head of size{" "}
            {m}, so it requests a consistency proof.
          </p>
          <div className="row" style={{ marginTop: 20 }}>
            <label className="row small" htmlFor="tamper-target">
              Entry to rewrite
              <select
                id="tamper-target"
                value={target}
                onChange={(e) => setTarget(+e.target.value)}
                style={{ minHeight: 44, borderRadius: 10, padding: "0 10px", background: "#1f262e", border: "1px solid #2a313a" }}
              >
                {Array.from({ length: m }, (_, i) => (
                  <option key={i} value={i}>
                    #{i}
                  </option>
                ))}
              </select>
            </label>
            <button className="btn yellow" onClick={run}>
              Run the attack
            </button>
          </div>
        </div>
        <div className="stack">
          <div className="card flat" style={{ background: "#171c22", borderColor: "#2a313a" }}>
            <ul className="checks">
              <li>
                <span className={`mark ${ran ? (ran.honest ? "ok" : "bad") : "na"}`}>{ran ? (ran.honest ? "✓" : "✕") : "1"}</span>
                <div>
                  <b>Honest log grows from {m} to {n} entries</b>
                  <span>{ran ? (ran.honest ? "Consistency proof verifies: the old tree is a prefix of the new one." : "Unexpected failure") : "Waiting"}</span>
                </div>
              </li>
              <li>
                <span className={`mark ${ran ? (ran.forged ? "ok" : "bad") : "na"}`}>{ran ? (ran.forged ? "✓" : "✕") : "2"}</span>
                <div>
                  <b>Dishonest log rewrites entry #{target}</b>
                  <span>
                    {ran
                      ? ran.forged
                        ? "Unexpected: forged proof accepted"
                        : "Rejected. No proof can connect the old signed root to a tree with a changed past without breaking SHA-256."
                      : "Waiting"}
                  </span>
                </div>
              </li>
            </ul>
          </div>
          <p className="small" style={{ color: "#a8b1bd" }}>
            Because the old signed head is evidence, a caught operator cannot deny it. Real deployments add independent witnesses that cosign heads, so everyone sees the same log.
          </p>
        </div>
      </div>
    </section>
  );
}
