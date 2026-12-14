import { Proof } from "./Proof";
import { LiquidButton, LiquidRange } from "./LiquidControls";
import React, { useEffect, useState } from "react";
import { request, upload, download, Job, Detail } from "./api";

function useLoad<T>(path: string, version = 0) {
  const [data, set] = useState<T>(),
    [error, fail] = useState("");
  useEffect(() => {
    let live = true;
    set(undefined);
    fail("");
    request<T>(path)
      .then((v) => {
        if (live) set(v);
      })
      .catch((e) => {
        if (live) fail(e.message);
      });
    return () => {
      live = false;
    };
  }, [path, version]);
  return { data, error };
}
export function Login({ done }: { done: (role: string) => void }) {
  const [privateMode, setPrivate] = useState(false);
  const [key, issued] = useState("");
  useEffect(() => { request<{mode:string}>("/health").then(r => setPrivate(r.mode === "production")).catch(() => fail("Service unavailable")); }, []);
  const [password, set] = useState(""),
    [error, fail] = useState("");
  return (
    <form
      className="panel narrow"
      onSubmit={async (e) => {
        e.preventDefault();
        try {
          const session = await request<{ role: string }>("/login", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ password }),
          });
          done(session.role);
        } catch (e) {
          fail(String(e));
        }
      }}
    >
      <small>ANALYST ACCESS</small>
      <h2>Sign in to the workspace</h2>
      <label>
        {privateMode ? "Private workspace key" : "Analyst password"}
        <input
          required
          type="password"
          autoComplete="current-password"
          value={password}
          onChange={(e) => set(e.target.value)}
        />
      </label>
      <LiquidButton className="primary">Sign in</LiquidButton>
      {privateMode && !key && <LiquidButton type="button" onClick={async () => {
        try {
          const account = await request<{key:string}>("/workspaces", {method:"POST", body:"{}"});
          issued(account.key); set(account.key);
        } catch (e) { fail(String(e)); }
      }}>Create private workspace</LiquidButton>}
      {key && <p>Save this secret key in your password manager before signing in. It cannot be recovered. <code>{key}</code></p>}
      <p role="alert">{error}</p>
    </form>
  );
}
export function Analysis({ open }: { open: (id: string) => void }) {
  const [file, set] = useState<File>(),
    [busy, wait] = useState(false),
    [pct, progress] = useState(0),
    [error, fail] = useState("");
  return (
    <section className="panel">
      <h2>Submit media</h2>
      <label
        className="drop"
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          set(e.dataTransfer.files[0]);
        }}
      >
        {file?.name || "Drop an audio or video file here"}
        <small>WAV, MP4 or WebM · up to 64 MiB</small>
        <input
          aria-label="Media file"
          type="file"
          accept=".wav,.mp4,.webm"
          onChange={(e) => set(e.target.files?.[0])}
        />
      </label>
      <LiquidButton
        className="primary"
        disabled={!file || busy}
        onClick={async () => {
          if (!file) return;
          wait(true);
          fail("");
          try {
            if (file.size > 67108864) throw Error("Maximum size is 64 MiB");
            const job = await upload(file, progress);
            open(job.id);
          } catch (e) {
            fail(String(e));
          } finally {
            wait(false);
          }
        }}
      >
        {busy ? "Uploading " + pct + "%" : "Start analysis"}
      </LiquidButton>
      <p role="alert">{error}</p>
    </section>
  );
}
export function Catalog({ open }: { open: (id: string) => void }) {
  const { data, error } = useLoad<Job[]>("/jobs");
  return (
    <section className="panel">
      <h2>Recent analyses</h2>
      {error ||
        (!data
          ? "Loading…"
          : !data.length
            ? "No media submitted yet."
            : data.map((j) => (
                <LiquidButton className="row" key={j.id} onClick={() => open(j.id)}>
                  <b>{j.name}</b>
                  <span>{j.status}</span>
                  <time>{new Date(j.created * 1000).toLocaleString()}</time>
                </LiquidButton>
              )))}
    </section>
  );
}
function FrameProof({ id, count }: { id: string; count: number }) {
  const [frame, set] = useState(0);
  const { data, error } = useLoad<{
    hash: string;
    path: { side: string; hash: string }[];
    certificate: Detail["certificate"];
  }>("/jobs/" + id + "/frames/" + frame);
  return (
    <div>
      <h3>Decoded frame provenance</h3>
      <label>
        Frame {frame + 1} of {count}
        <LiquidRange
          min="0"
          max={count - 1}
          value={frame}
          onChange={(e) => set(+e.target.value)}
        />
      </label>
      {data ? (
        <>
          <Proof
            leaf={data.hash}
            path={data.path}
            root={data.certificate.manifest.merkle_root}
          />
          <LiquidButton
            onClick={() => download(id + "-frames.json", data.certificate)}
          >
            Download frame certificate
          </LiquidButton>
        </>
      ) : (
        <p>{error || "Loading frame proof…"}</p>
      )}
    </div>
  );
}
export function RecordView({ id }: { id: string }) {
  const {data: session} = useLoad<{mode:string}>("/session");
  const [v, refresh] = useState(0),
    [i, set] = useState(0);
  const { data: d, error } = useLoad<Detail>("/jobs/" + id, v),
    proof = useLoad<{ hash: string; path: { side: string; hash: string }[] }>(
      "/jobs/" + id + "/proof/" + i,
    );
  useEffect(() => {
    if (!d || !["queued", "processing", "inference_queued", "inference_running"].includes(d.status)) return;
    const t = setTimeout(() => refresh((v) => v + 1), 1500);
    return () => clearTimeout(t);
  }, [d]);
  if (!d) return <p>{error || "Loading record…"}</p>;
  return (
    <section className="panel">
      <small>PROVENANCE RECORD</small>
      <h2>{d.name}</h2>
      {session?.mode === "production" && <p>Uploads expire after seven days. <LiquidButton onClick={async () => {
        if (!confirm("Permanently delete this upload and its report?")) return;
        try { await request("/jobs/" + id, {method:"DELETE"}); location.hash = "provenance"; }
        catch (e) { alert(String(e)); }
      }}>Delete upload</LiquidButton></p>}
      {d.certificate.manifest.media_type?.startsWith("video/") && <a className="liquid-control" href={"#engine/" + id}>Inspect video in ML Engine →</a>}
      <article className="readable-report">
        <h3>Digital signature report</h3>
        <p>This record identifies your uploaded file, {d.name}, containing {d.certificate.manifest.size.toLocaleString()} bytes. VeriStream created a digital fingerprint of its contents and signed a record of that fingerprint.</p>
        <ol className="signature-story">
          <li>File received — the original upload is recorded.</li>
          <li>Fingerprint created — a unique value represents the exact file contents.</li>
          <li>Blocks linked — {d.certificate.manifest.leaf_count} blocks form one integrity record.</li>
          <li>Record signed — the certificate can be checked using the trusted public key.</li>
        </ol>
        <small>Animated explanation of completed signing steps. Processing status below updates from the server.</small>
        <p>Use this certificate later to check whether a file is identical to the version uploaded here. A valid signature does not prove that the video depicts a real event or has never been edited.</p>
        <p>Model analysis: {d.result?.description || "No model result is available yet."}</p>
        <LiquidButton onClick={() => window.print()}>Export PDF / Print report</LiquidButton>
      </article>
      <p>
        {d.status} · {d.result?.description}
      </p>
      {d.result?.source === "ml_preview" && d.result.video_fake_score != null && (
        <div className="panel">
          <h3>Experimental video score</h3>
          <p>{(d.result.video_fake_score * 100).toFixed(1)}% manipulation score</p>
          <p>
            Uncalibrated research output, not a verdict. The preview does not
            analyze audio{d.result.audio_status === "present_unanalyzed" ? "; an audio track was detected but not analyzed." : "."}
          </p>
          {d.result.model_version && <small>MODEL · {d.result.model_version}</small>}
        </div>
      )}
      <details className="technical-details"><summary>Technical evidence and fingerprints</summary>
      {d.result?.frames && (
        <FrameProof id={id} count={d.result.frames.leaves.length} />
      )}{" "}
      {d.result?.frame_status && <p>{d.result.frame_status}</p>}
      <h3>Signed ingestion manifest</h3>
      <small>FILE SHA-256</small>
      <code>{d.certificate.manifest.sha256}</code>
      <small>MERKLE ROOT</small>
      <code>{d.certificate.manifest.merkle_root}</code>
      <label>
        Byte block {i + 1} of {d.certificate.manifest.leaf_count}
          <LiquidRange
          min="0"
          max={d.certificate.manifest.leaf_count - 1}
          value={i}
          onChange={(e) => set(+e.target.value)}
        />
      </label>
      {proof.data ? (
        <Proof
          leaf={proof.data.hash}
          path={proof.data.path}
          root={d.certificate.manifest.merkle_root}
        />
      ) : (
        <p>{proof.error}</p>
      )}
      </details>
      <LiquidButton onClick={() => download(id + "-certificate.json", d.certificate)}>
        Download certificate
      </LiquidButton>{" "}
      <LiquidButton onClick={() => download(id + "-report.json", d)}>
        Export report
      </LiquidButton>
    </section>
  );
}
export function Verify() {
  const [cert, set] = useState<File>(),
    [media, file] = useState<File>(),
    [message, show] = useState("");
  return (
    <form
      className="panel narrow"
      onSubmit={async (e) => {
        e.preventDefault();
        if (!cert) return;
        try {
          if (cert.size > 16384) throw Error("Certificate exceeds 16 KiB");
          const body = new FormData();
          body.set("certificate", await cert.text());
          if (media) body.set("media", media);
          const r = await request<{
            signature_valid: boolean;
            file_matches: boolean | null;
          }>("/verify", { method: "POST", body });
          show(
            !r.signature_valid
              ? "Invalid signature or untrusted signing key."
              : r.file_matches === false
                ? "Signature verified. Supplied media differs from the signed digest."
                : r.file_matches
                  ? "Signature verified. Media matches the signed digest."
                  : "Signature verified against the trusted key registry.",
          );
        } catch (e) {
          show(String(e));
        }
      }}
    >
      <h2>Verify a certificate</h2>
      <p>
        Check the signature and optionally compare the original media with its
        signed digest.
      </p>
      <label>
        Provenance certificate
        <input
          type="file"
          required
          accept=".json"
          onChange={(e) => {show(""); set(e.target.files?.[0]);}}
        />
      </label>
      <label>
        Media for integrity check (optional)
        <input type="file" onChange={(e) => {show(""); file(e.target.files?.[0]);}} />
      </label>
      <LiquidButton className="primary">Verify signature</LiquidButton>
      <p role="status">{message}</p>
      {message && <article className="readable-report"><h3>Verification report</h3><p>Certificate: {cert?.name}. Media: {media?.name || "No media supplied"}.</p><p>{message}</p><p>A matching file means its bytes agree with the signed record. Signature verification checks the trusted signer. These checks do not determine whether the scenes in a video are true.</p><LiquidButton type="button" onClick={() => window.print()}>Export PDF / Print report</LiquidButton></article>}
    </form>
  );
}
export function Audit() {
  const [query, set] = useState(""),
    [offset, page] = useState(0);
  const { data, error } = useLoad<
    { id: number; created: number; action: string; job: string }[]
  >("/audit?offset=" + offset + "&search=" + encodeURIComponent(query));
  return (
    <section className="panel">
      <h2>Audit history</h2>
      <input
        placeholder="Search event or job ID"
        aria-label="Search events"
        value={query}
        onChange={(e) => {
          set(e.target.value);
          page(0);
        }}
      />
      {error ||
        (!data
          ? "Loading…"
          : data.length === 0
            ? "No events found."
            : data.map((r) => (
                <div className="row" key={r.id}>
                  <b>{r.action}</b>
                  <span>{r.job}</span>
                  <time>{new Date(r.created * 1000).toLocaleString()}</time>
                </div>
              )))}
      <LiquidButton disabled={!offset} onClick={() => page(offset - 30)}>
        Previous
      </LiquidButton>{" "}
      <LiquidButton disabled={data?.length !== 30} onClick={() => page(offset + 30)}>
        Next
      </LiquidButton>{" "}
      <LiquidButton
        disabled={!data}
        onClick={() => download("audit-page.json", data)}
      >
        Export page
      </LiquidButton>
    </section>
  );
}
export function Monitoring() {
  const [v, refresh] = useState(0),
    { data, error } = useLoad<{
      mode: string;
      storage: string;
      worker: string;
      jobs_by_status: Record<string, number>;
    }>("/monitor", v);
  return (
    <section className="panel">
      <h2>System monitoring</h2>
      {error ||
        (!data ? (
          "Loading…"
        ) : (
          <>
            <div className="stats">
              {Object.entries({
                Mode: data.mode,
                Storage: data.storage,
                Worker: data.worker,
              }).map(([k, v]) => (
                <div key={k}>
                  <small>{k}</small>
                  <strong>{v}</strong>
                </div>
              ))}
            </div>
            <h3>Job counts</h3>
            {Object.entries(data.jobs_by_status).map(([k, v]) => (
              <p key={k}>
                {k} · {v}
              </p>
            ))}
            {!Object.keys(data.jobs_by_status).length && (
              <p>No jobs recorded.</p>
            )}
          </>
        ))}
      <LiquidButton onClick={() => refresh(v + 1)}>Refresh metrics</LiquidButton>
    </section>
  );
}

export function Dashboard() {
  const { data, error } = useLoad<{
    total: number;
    signed: number;
    queued: number;
    inconclusive: number;
    unavailable: number;
  }>("/dashboard");
  return (
    <section className="panel">
      <small>CATALOG TOTALS</small>
      <h2>Analysis activity</h2>
      {data ? (
        <div className="stats">
          {[
            ["Media scans", data.total],
            ["Signed records", data.signed],
            ["Queued", data.queued],
            ["Mock inconclusive", data.inconclusive],
            ["Inference unavailable", data.unavailable],
          ].map(([label, value]) => (
            <div key={label}>
              <small>{label}</small>
              <strong>{value}</strong>
            </div>
          ))}
        </div>
      ) : (
        <p>{error || "Loading catalog…"}</p>
      )}
    </section>
  );
}
