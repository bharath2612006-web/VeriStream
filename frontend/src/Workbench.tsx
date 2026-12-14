import React, { useEffect, useState } from "react";
import { frameImageUrl, Job, Detail, mediaUrl, request } from "./api";
import { Proof } from "./Proof";
import { LiquidLink } from "./LiquidControls";

type FrameProof = {
  hash: string;
  path: { side: string; hash: string }[];
  certificate: Detail["certificate"];
};

const pending = new Set(["queued", "processing", "inference_queued", "inference_running"]);

export function Workbench() {
  const [note, setNote] = useState("");
  const [observations, setObservations] = useState<{job: string; frame: number; text: string}[]>([]);
  const [jobs, setJobs] = useState<Job[]>(),
    [selected, setSelected] = useState(""),
    [catalogError, setCatalogError] = useState(""),
    [record, setRecord] = useState<Detail>(),
    [recordError, setRecordError] = useState(""),
    [refresh, setRefresh] = useState(0),
    [frame, setFrame] = useState(0),
    [shownFrame, setShownFrame] = useState(0),
    [proof, setProof] = useState<FrameProof>(),
    [proofError, setProofError] = useState("");

  useEffect(() => {
    let live = true;
    request<Job[]>("/jobs")
      .then((items) => {
        if (!live) return;
        const videos = items.filter((item) => item.media_type?.startsWith("video/"));
        setJobs(videos);
        setSelected((current) => current || videos[0]?.id || "");
      })
      .catch((error) => live && setCatalogError(error.message));
    return () => {
      live = false;
    };
  }, []);

  useEffect(() => {
    if (!selected) return;
    let live = true;
    request<Detail>("/jobs/" + encodeURIComponent(selected))
      .then((value) => {
        if (!live) return;
        setRecord(value);
        setRecordError("");
        const last = Math.max(0, (value.result?.frames?.leaves.length || 1) - 1);
        setFrame((current) => Math.min(current, last));
        setShownFrame((current) => Math.min(current, last));
      })
      .catch((error) => live && setRecordError(error.message));
    return () => {
      live = false;
    };
  }, [selected, refresh]);

  useEffect(() => {
    if (!record || !pending.has(record.status)) return;
    const timer = setTimeout(() => setRefresh((value) => value + 1), 1500);
    return () => clearTimeout(timer);
  }, [record?.status, record]);

  useEffect(() => {
    if (!selected || !record?.result?.frames?.leaves.length) return;
    let live = true;
    setProof(undefined);
    setProofError("");
    request<FrameProof>(
      "/jobs/" + encodeURIComponent(selected) + "/frames/" + shownFrame,
    )
      .then((value) => live && setProof(value))
      .catch((error) => live && setProofError(error.message));
    return () => {
      live = false;
    };
  }, [selected, shownFrame, record?.result?.frames?.leaves.length]);

  useEffect(() => {
    const timer = setTimeout(() => setShownFrame(frame), 180);
    return () => clearTimeout(timer);
  }, [frame]);

  const frames = record?.result?.frames?.leaves || [],
    frameImage = selected ? frameImageUrl(selected, shownFrame) : "";

  return (
    <section className="panel workbench">
      <small>UPLOADED VIDEO INSPECTOR</small>
      <h2>Review a video and document what you find</h2>
      <p>Use this workspace to inspect a suspicious moment, note visible details, and create a review report. Your observations are manual review notes, not automated detection results. Notes stay in this page until you export or leave it.</p>
      <p>
        Play your upload on the left. Move the slider to inspect individual pictures on the right. Frame inspection helps you examine visual details; the fingerprint check confirms that the recorded frame belongs to this upload.
      </p>

      {catalogError ? (
        <div className="notice">
          <p>Sign in as an analyst to load uploaded videos.</p>
          <LiquidLink className="primary" href="#analysis">Open Media analysis to sign in</LiquidLink>
        </div>
      ) : !jobs ? (
        <p>Loading your uploaded videos…</p>
      ) : jobs.length === 0 ? (
        <div className="notice">
          <p>No uploaded videos are available in this workspace yet.</p>
          <LiquidLink className="primary" href="#analysis">Upload a video</LiquidLink>
        </div>
      ) : (
        <>
          <label className="video-select">
            Uploaded video
            <select
              aria-label="Uploaded video"
              value={selected}
              onChange={(event) => {
                setSelected(event.target.value);
                setNote("");
                setRecord(undefined);
                setFrame(0);
                setShownFrame(0);
              }}
            >
              {jobs.map((job) => (
                <option key={job.id} value={job.id}>
                  {job.name} · {job.status}
                </option>
              ))}
            </select>
          </label>

          {recordError ? <p role="alert">{recordError}</p> : !record ? (
            <p>Loading video record…</p>
          ) : (
            <>
              <p className="record-status" role="status">
                {record.status}{record.result?.description ? ` · ${record.result.description}` : ""}
              </p>

              <div className="video-review-grid">
                <div>
                  <h3>Uploaded video</h3>
                  <video
                    className="original-video"
                    controls
                    playsInline
                    preload="metadata"
                    src={mediaUrl(selected)}
                    aria-label="Original uploaded video"
                  />
                  <small>Original media · served from the private upload store</small>
                </div>
                <div>
                  <h3>Decoded frame {String(shownFrame + 1).padStart(3, "0")}</h3>
                  {frames.length ? (
                    <img
                      className="decoded-frame"
                      src={frameImage}
                      alt={`Frame ${shownFrame + 1} decoded from ${record.name}`}
                      key={frameImage}
                      onLoad={(event) => {
                        event.currentTarget.hidden = false;
                      }}
                    />
                  ) : (
                    <div className="frame-empty" role="status">
                      {record.result?.frame_status || (pending.has(record.status)
                        ? "Waiting for the video frames to be decoded…"
                        : "No decoded frame previews were recorded for this video.")}
                    </div>
                  )}
                  {frames.length > 0 && (
                    <label className="frame-range">
                      Sampled frame {frame + 1} of {frames.length}
                      <input
                        aria-label="Frame scrubber"
                        type="range"
                        min="0"
                        max={frames.length - 1}
                        value={frame}
                        onChange={(event) => { const next = Number(event.target.value); setFrame(next); }}
                        onPointerUp={(event) => setShownFrame(Number(event.currentTarget.value))}
                        onKeyUp={(event) => setShownFrame(Number(event.currentTarget.value))}
                        onBlur={(event) => setShownFrame(Number(event.currentTarget.value))}
                      />
                      <span><button type="button" disabled={frame === 0} onClick={() => setFrame(frame - 1)}>← Previous frame</button> <button type="button" disabled={frame === frames.length - 1} onClick={() => setFrame(frame + 1)}>Next frame →</button></span><small>Inspecting the first {frames.length} frames. Play the original video to watch the complete clip.</small>
                    </label>
                  )}
                </div>
              </div>

              <section className="readable-report">
                <h3>Record an observation</h3>
                <p>Inspect the selected frame for details worth reviewing, such as an unexpected cut or an inconsistent object. Describe what you can see without assuming the cause.</p>
                <label>Note for frame {shownFrame + 1}<textarea value={note} onChange={event => setNote(event.target.value)} placeholder="Describe the visible detail and why it needs review…" /></label>
                <button type="button" disabled={!note.trim()} onClick={() => { setObservations([...observations, {job: selected, frame: shownFrame, text: note.trim()}]); setNote(""); }}>Save observation</button>
                <h3>Review report · {record.name}</h3>
                {observations.filter(item => item.job === selected).map((item, index) => <p key={index}>Frame {item.frame + 1} · {item.text} <button type="button" onClick={() => setFrame(item.frame)}>Inspect</button></p>)}
                {!observations.some(item => item.job === selected) && <p>No observations saved yet.</p>}
                <p>This report records human observations. Fingerprint checks establish recorded integrity and do not establish whether a scene is authentic.</p>
                <button type="button" onClick={() => window.print()}>Print / Save review as PDF</button>
              </section>
              {proof && (
                <details className="frame-proof"><summary>File fingerprint details — how we check this frame has not changed</summary>
                  <Proof
                    leaf={proof.hash}
                    path={proof.path}
                    root={proof.certificate.manifest.merkle_root}
                    showSimulation={false}
                  />
                  <p>
                    This proof checks the processed frame sample’s hash against
                    its signed frame record. It does not identify manipulation.
                  </p>
                </details>
              )}
              {proofError && <p role="alert">Frame proof: {proofError}</p>}

              {record.result?.video_fake_score != null ? (
                <div className="notice">
                  <small>AKARSH’S ML ENGINE · VIDEO RESULT</small>
                  <strong>{(record.result.video_fake_score * 100).toFixed(1)}%</strong>
                  <p>
                    Uncalibrated video-level score. The connected preview does not
                    provide a separate manipulation score for each frame or analyze audio.
                  </p>
                </div>
              ) : (
                <div className="notice">
                  <small>ML ENGINE HAS NO RESULT FOR THIS UPLOAD</small>
                  <p>
                    The workbench displays real frames and their integrity proofs.
                    An automated per-frame manipulation detector and heatmap are
                    not connected, so none are shown as findings.
                  </p>
                </div>
              )}
            </>
          )}
        </>
      )}
    </section>
  );
}
