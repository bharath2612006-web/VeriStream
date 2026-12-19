import React, { useEffect, useState } from "react";
import { Detail, Job, mediaUrl, request } from "./api";

function ModelResult({record}: {record: Detail}) {
  const saved = record.result;
  const local = import.meta.env.DEV && (saved?.is_mock === true || saved?.source === "demo");
  const [preview, setPreview] = useState<(NonNullable<Detail["result"]> & {revision?: string}) | null>(null);
  const [problem, setProblem] = useState("");
  const [attempt, retry] = useState(0);
  useEffect(() => {
    if (!local) return;
    const controller = new AbortController();
    const signal = controller.signal;
    const timeout = window.setTimeout(() => controller.abort(), 75000);
    async function run() {
      const manifest = record.certificate.manifest;
      if (manifest.media_type !== "video/mp4" || manifest.size > 32 * 1024 * 1024)
        throw Error("Preview requires an H.264 MP4 up to 32 MiB.");
      const original = await fetch(mediaUrl(record.id), {signal});
      if (original.status !== 200) throw Error("Original video unavailable.");
      const video = await original.blob();
      if (video.size !== manifest.size) throw Error("Incomplete original video.");
      const response = await fetch("/local-preview", {
        method:"POST", signal, body:video, headers:{"Content-Type":"video/mp4"}, credentials:"omit"
      });
      const data = await response.json().catch(() => null);
      if (!response.ok || data?.status !== "completed" || data.is_mock !== false ||
          !Number.isFinite(data.video_fake_score) || data.video_fake_score < 0 || data.video_fake_score > 1)
        throw Error(data?.error?.code || "Local model unavailable.");
      if (!signal.aborted) setPreview({...data, revision: response.headers.get("X-VeriStream-Checkpoint")});
    }
    let active = true;
    run().catch(e => { if (active) setProblem(signal.aborted ? "Analysis timed out." : e.message); })
      .finally(() => clearTimeout(timeout));
    return () => { active = false; clearTimeout(timeout); controller.abort(); };
  }, [record.id, local, attempt]);
  const result = local ? preview : saved?.source === "ml_preview" && saved.is_mock === false ? saved : null;
  const phase22 = local && preview?.revision === "phase22-epoch3";
  const threshold = phase22 ? 0.48 : 0.5;
  const score = result?.video_fake_score;
  if (problem) return <div role="alert">{problem} <button onClick={() => {setProblem(""); retry(n => n+1);}}>Retry analysis</button></div>;
  if (score == null) return <p role="status">{local ? "Scoring the original video…" : saved?.description || "Waiting for processing."}</p>;
  return <div className="ml-output" aria-live="polite">
    <div className="ml-metrics">
      <div><h3>Experimental classification <strong>{score >= threshold ? "Deepfake" : "Real"}</strong></h3>Based on video only</div>
      <div><h3>Video score <strong>{score.toFixed(4)} <span>/ 1</span></strong></h3>
        <div className="ml-scale" aria-hidden="true"><div style={{width: score * 100 + "%"}} /></div>
        Deepfake threshold ≥ {threshold}
      </div>
      <div><h3>Audio <strong>{result?.audio_status === "no_track" ? "No track" : result?.audio_status === "present_unanalyzed" ? "Track present" : "Unknown"}</strong></h3>
        {result?.audio_status === "no_track" ? "No audio to analyze" : "Audio analysis unavailable"}
      </div>
    </div>
    <div className="ml-notes">
      <b>Experimental result</b> · The score is uncalibrated.
      {phase22 && <div>Phase 2.2 · Epoch 3 · Eight video frames. Each uses the largest detected face or the full frame if no face is found. On FaceForensics++, this model flagged 29 of 140 originals and missed 48 of 560 edits.</div>}
      {local && preview?.revision === "phase1-epoch6" && <div>Phase 1 · Epoch 6 · 75% accuracy on 280 FaceForensics++ test clips. Missed 43 of 140 edits and flagged 27 of 140 originals.</div>}
      {local && preview?.revision === "local-pilot" && <div>Local pilot · Flagged 9 of 10 real test clips as deepfakes.</div>}
      <div>Model · {result?.model_version}</div>
      {local && <div>Local preview only. The signed report still shows the demo result.</div>}
    </div>
  </div>;
}

type Samples = {proxy: boolean; audio: boolean | null; frames: {image: string; brightness: number}[]};

export function Engine({initial}: {initial?: string}) {
  const [jobs, list] = useState<Job[]>([]);
  const [id, choose] = useState(initial || "");
  const [samples, show] = useState<Samples>();
  const [record, update] = useState<Detail>();
  const [error, fail] = useState("");
  useEffect(() => {
    request<Job[]>("/jobs").then(items => {
      const videos = items.filter(j => j.media_type?.startsWith("video/"));
      list(videos);
      choose(current => current || videos[0]?.id || "");
    }).catch(e => fail(e.message));
  }, []);
  useEffect(() => {
    if (!id) return;
    const controller = new AbortController();
    const signal = controller.signal;
    let timer: number | undefined;
    const path = "/jobs/" + encodeURIComponent(id);
    const report = (e: Error) => { if (!signal.aborted) fail(e.message); };
    function poll() {
      request<Detail>(path, {signal}).then(d => {
        if (signal.aborted) return;
        update(d);
        if (["queued","processing","inference_queued","inference_running"].includes(d.status))
          timer = window.setTimeout(poll, 2000);
      }).catch(report);
    }
    poll();
    request<Samples>(path + "/samples", {signal}).then(data => {
      if (!signal.aborted) show(data);
    }).catch(report);
    return () => { controller.abort(); clearTimeout(timer); };
  }, [id]);
  return <section className="panel">
    <small>AKARSH’S VIDEO ENGINE</small>
    <h2>Video analysis</h2>
    <p>These four preview images are for visual review. A short edit between them can go unseen.</p>
    <a className="liquid-control" href="#analysis">Upload a video</a>
    {jobs.length > 0 && <label>Choose an upload<select value={id} onChange={e => {
      choose(e.target.value); show(undefined); update(undefined); fail("");
      history.replaceState(null, "", "#engine/" + e.target.value);
    }}>{jobs.map(j => <option key={j.id} value={j.id}>{j.name} · {new Date(j.created * 1000).toLocaleString()}</option>)}</select></label>}
    {error && <p role="alert">{error}</p>}
    {id && !samples && !error && <p role="status">Decoding the video and selecting four pictures…</p>}
    {samples && <>
      <h3>Preview frames</h3>
      <p>{samples.proxy ? "The original was outside the preview limits. These pictures come from a resized copy covering up to the first 60 seconds. No score is calculated from this copy." : "The engine decoded the original upload. " + (samples.audio ? "An audio track is present." : "No audio track was found.")}</p>
      <div className="sample-grid">{samples.frames.map((f,i) => <figure key={i}>
        <img src={"data:image/jpeg;base64," + f.image} alt={"Video sample " + (i+1)} />
        <figcaption>{["Start","One third","Two thirds","End"][i]} · {f.brightness}% brightness</figcaption>
      </figure>)}</div>
      <p>Brightness is the average light level in each picture. Check dark or washed-out pictures before relying on visual details.</p>
    </>}
    {record && <>
      <ModelResult key={id} record={record} />
      <a className="liquid-control" href={"#provenance/" + id}>Open signed report</a></>}
  </section>;
}
