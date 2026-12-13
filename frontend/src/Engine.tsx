import React, { useEffect, useState } from "react";
import { Detail, Job, request } from "./api";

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
  const result = record?.result;
  const score = result?.source === "ml_preview" && !result.is_mock ? result.video_fake_score : null;
  return <section className="panel">
    <small>AKARSH’S VIDEO ENGINE</small>
    <h2>What does the model see?</h2>
    <p>Check whether the four selected pictures capture the event you care about. A short edit between them can go unseen.</p>
    <a className="liquid-control" href="#analysis">Upload a video</a>
    {jobs.length > 0 && <label>Choose an upload<select value={id} onChange={e => {
      choose(e.target.value); show(undefined); update(undefined); fail("");
      history.replaceState(null, "", "#engine/" + e.target.value);
    }}>{jobs.map(j => <option key={j.id} value={j.id}>{j.name} · {new Date(j.created * 1000).toLocaleString()}</option>)}</select></label>}
    {error && <p role="alert">{error}</p>}
    {id && !samples && !error && <p role="status">Decoding the video and selecting four pictures…</p>}
    {samples && <>
      <h3>Four samples from the video</h3>
      <p>{samples.proxy ? "The original was outside the preview limits. These pictures come from a resized copy covering up to the first 60 seconds. No score is calculated from this copy." : "The engine decoded the original upload. " + (samples.audio ? "An audio track is present." : "No audio track was found.")}</p>
      <div className="sample-grid">{samples.frames.map((f,i) => <figure key={i}>
        <img src={"data:image/jpeg;base64," + f.image} alt={"Video sample " + (i+1)} />
        <figcaption>{["Start","One third","Two thirds","End"][i]} · {f.brightness}% brightness</figcaption>
      </figure>)}</div>
      <p>Brightness is the average light level in each picture. Check dark or washed-out pictures before relying on visual details.</p>
    </>}
    {record && <><h3>Experimental model result</h3>
      <p>{score != null ? "Video score " + score.toFixed(3) + " out of 1. Higher scores indicate more resemblance to edited training clips. This is an uncalibrated research result." : result?.is_mock ? "This upload used the demonstration worker. No trained model score was produced." : result?.description || "Waiting for processing."}</p>
      <a className="liquid-control" href={"#provenance/" + id}>Open signed report</a></>}
  </section>;
}
