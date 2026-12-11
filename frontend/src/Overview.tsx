import { FixtureTree } from "./FixtureTree";
import { LiquidButton, LiquidLink, LiquidRange } from "./LiquidControls";
import React, { useEffect, useState } from "react";
import {
  Activity,
  ArrowUpRight,
  AudioLines,
  Box,
  Cpu,
  Fingerprint,
  GitFork,
  Network,
  ShieldCheck,
} from "lucide-react";
import {
  motion,
  useReducedMotion,
  useScroll,
  useTransform,
} from "framer-motion";

export function Workbench() {
  const [frame, setFrame] = useState(0),
    [play, setPlay] = useState(false),
    [overlay, setOverlay] = useState(true);
  useEffect(() => {
    if (!play) return;
    const t = setInterval(() => setFrame((f) => (f + 1) % 301), 100);
    return () => clearInterval(t);
  }, [play]);
  const score = Math.round(18 + 68 * Math.pow(Math.sin(frame / 38), 8));
  return (
    <section className="panel">
      <small>SYNTHETIC FIXTURE</small>
      <h2>Forensics workbench</h2>
      <div className="split">
        <div className="viewport">
          <svg
            viewBox="0 0 250 160"
            role="img"
            aria-label="Synthetic facial landmark mesh"
          >
            <defs>
              <pattern
                id="grid"
                width="12"
                height="12"
                patternUnits="userSpaceOnUse"
              >
                <path d="M12 0H0V12" fill="none" stroke="#27342c" />
              </pattern>
            </defs>
            <rect width="250" height="160" fill="url(#grid)" />
            <g
              transform={"translate(" + Math.sin(frame / 30) * 4 + " 0)"}
              fill="none"
              stroke="#83bb91"
            >
              <path d="M85 42Q125 5 165 42L158 96 143 124 125 136 105 124 90 96Z M85 42L107 63 125 48 146 63 165 42 M107 63L125 92 146 63 M90 96L107 63 102 104 125 117 149 104 146 63 158 96 M102 104L125 92 149 104 M125 117V136" />
            </g>
            {overlay && (
              <ellipse
                cx="144"
                cy="68"
                rx={score / 5}
                ry="12"
                fill="#ff3b5c"
                opacity={score / 120}
              />
            )}
          </svg>
        </div>
        <div>
          <h3>Frame {String(frame).padStart(3, "0")}</h3>
          <p>
            {(frame / 30).toFixed(2)} s · Fixture anomaly score {score}%
          </p>
          <div className="bars">
            {Array.from({ length: 44 }, (_, i) => (
              <i
                key={i}
                style={{
                  height: 8 + 32 * Math.abs(Math.sin(i * 0.84 + frame / 14)),
                }}
              />
            ))}
          </div>
          <label>
            Frame scrubber
            <LiquidRange
              min="0"
              max="300"
              value={frame}
              onChange={(e) => setFrame(+e.target.value)}
            />
          </label>
          <LiquidButton onClick={() => setPlay(!play)}>
            {play ? "Pause" : "Play"}
          </LiquidButton>{" "}
          <LiquidButton onClick={() => setOverlay(!overlay)}>
            {overlay ? "Hide" : "Show"} heatmap
          </LiquidButton>
        </div>
      </div>
      <FixtureTree frame={frame} setFrame={setFrame} />
    </section>
  );
}
export function Simulator() {
  const [rate, setRate] = useState(800),
    accepted = Math.min(3200, rate);
  return (
    <section className="panel">
      <small>CAPACITY SIMULATION</small>
      <h2>Traffic split</h2>
      <label>
        Offered load · {rate.toLocaleString()} req/s
        <LiquidRange
          min="100"
          max="10000"
          step="100"
          value={rate}
          onChange={(e) => setRate(+e.target.value)}
        />
      </label>
      <div className="stats">
        {[
          ["CPU verification", Math.round(accepted * 0.8)],
          ["GPU inference", Math.round(accepted * 0.2)],
          ["Rate limited", rate - accepted],
        ].map(([k, v]) => (
          <div key={k}>
            <small>{k}</small>
            <strong>
              {v}
              <em> /s</em>
            </strong>
          </div>
        ))}
      </div>
      <div className="stats">
        <div>
          <small>GPU utilization</small>
          <strong>
            {Math.min(100, Math.round(((accepted * 0.2) / 600) * 100))}%
          </strong>
        </div>
        <div>
          <small>Queue growth</small>
          <strong>
            {Math.max(0, Math.round(accepted * 0.2 - 600))} <em>jobs/s</em>
          </strong>
        </div>
        <div>
          <small>Modeled GPU p95</small>
          <strong>
            {Math.round(142 + Math.pow(accepted / 3200, 3) * 140)} <em>ms</em>
          </strong>
        </div>
      </div>
      <label>
        Admission bucket · {Math.max(0, 3200 - accepted)} spare tokens/s
        <progress max="3200" value={3200 - accepted} />
      </label>
    </section>
  );
}
export function Overview() {
  const [step, setStep] = useState(-1),
    reduced = useReducedMotion();
  const { scrollYProgress } = useScroll();
  const packetOffset = useTransform(scrollYProgress, [0, 1], [0, -398]);
  useEffect(() => {
    if (step < 0 || step >= 3) return;
    const t = setTimeout(() => setStep(step + 1), 550);
    return () => clearTimeout(t);
  }, [step]);
  return (
    <>
      <section className="hero"><svg className="signal-landscape" viewBox="0 0 1200 600" preserveAspectRatio="none" aria-hidden="true"><defs><linearGradient id="signal-light"><stop stopColor="#173c29"/><stop offset=".45" stopColor="#d6ff56"/><stop offset=".75" stopColor="#679c36"/><stop offset="1" stopColor="#23445b"/></linearGradient></defs>{Array.from({length:58},(_,i)=><path key={i} d={`M -80 ${360+i*2} C 170 ${580-i*4}, 380 ${90+i}, 520 ${270+Math.sin(i*.23)*15} S 830 ${570-i*5}, 1280 ${i*5-70}`} fill="none" stroke="url(#signal-light)" opacity={.18+(i%6)*.08} strokeWidth={i%8===0?2:.75}/>)}</svg>
        <motion.div
          initial={reduced ? false : { opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
        >
          <small className="kicker">
            <i /> MEDIA PROVENANCE FIREWALL
          </small>
          <h1>
            Cryptographic truth
            <br />
            for <span>synthetic media.</span>
          </h1>
          <p>
            Inspect manipulation signals and verify the chain of custody behind
            audio and video.
          </p>
          <LiquidLink className="primary liquid-cta" href="#analysis">
            Analyze media <ArrowUpRight size={17} />
          </LiquidLink>
        </motion.div>
        <div
          className="console"
          onPointerMove={(e) => {
            if (reduced || e.pointerType !== "mouse") return;
            const r = e.currentTarget.getBoundingClientRect();
            e.currentTarget.style.transform =
              "perspective(800px) rotateY(" +
              ((e.clientX - r.left) / r.width - 0.5) * 7 +
              "deg) rotateX(" +
              (0.5 - (e.clientY - r.top) / r.height) * 7 +
              "deg)";
          }}
          onPointerLeave={(e) => (e.currentTarget.style.transform = "")}
        >
          <div className="consolehead">
            <Fingerprint size={17} /> Signal console <small>DEMO</small>
          </div>
          <svg
            className="wave"
            viewBox="0 0 400 110"
            role="img"
            aria-label="Synthetic signal waveform"
          >
            {Array.from({ length: 92 }, (_, i) => {
              const h =
                6 +
                72 * Math.abs(Math.sin(i * 0.64 + step) * Math.sin(i * 0.09));
              return (
                <line
                  key={i}
                  x1={i * 4.4}
                  x2={i * 4.4}
                  y1={55 - h / 2}
                  y2={55 + h / 2}
                  stroke={i > 58 && i < 68 ? "#ff3b5c" : "#c8ff2e"}
                  strokeWidth="2"
                />
              );
            })}
          </svg>
          <p className="mono" aria-live="polite">
            {
              [
                "Ready for fixture scan",
                "Reading fixture frames…",
                "Checking audio signals…",
                "Resolving provenance…",
                "Fixture flagged · simulated result",
              ][step + 1]
            }
          </p>
          <LiquidButton className="primary" disabled={step >= 0 && step < 3} onClick={() => setStep(0)}>
            Simulate media scan
          </LiquidButton>
        </div>
      </section>
      <svg
        className="fiber"
        viewBox="0 0 1000 50"
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        {[12, 25, 38].map((y) => (
          <g key={y}>
            <path d={`M0 25 C250 25 380 25 500 25 S750 ${y} 1000 ${y}`} />
            <motion.path
              style={{ strokeDashoffset: reduced ? 0 : packetOffset }}
              className="packet"
              d={`M0 25 C250 25 380 25 500 25 S750 ${y} 1000 ${y}`}
            />
          </g>
        ))}
      </svg>
      <section className="pipeline">
        <small>PROCESSING ARCHITECTURE</small>
        <div>
          {[
            [Network, "NGINX L7"],
            [GitFork, "FastAPI"],
            [Cpu, "Inference"],
            [Activity, "pgvector"],
            [Box, "MinIO"],
            [ShieldCheck, "Ed25519"],
          ].map(([Icon, title]) => {
            const Symbol = Icon as typeof AudioLines;
            return (
              <article key={String(title)}>
                <Symbol size={22} />
                <b>{String(title)}</b>
              </article>
            );
          })}
        </div>
      </section>
      <Workbench />
      <Simulator />
    </>
  );
}
