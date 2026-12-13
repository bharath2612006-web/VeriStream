import { Aperture } from "./Aperture";
import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Hexagon,
  Activity,
  LayoutDashboard,
  ScanLine,
  SlidersHorizontal,
  GitBranch,
  ShieldCheck,
  History,
  Gauge,
} from "lucide-react";
import { Overview } from "./Overview";
import { Workbench } from "./Workbench";
import { Engine } from "./Engine";
import {
  Analysis,
  Audit,
  Catalog,
  Dashboard,
  Login,
  Monitoring,
  RecordView,
  Verify,
} from "./Operations";
import { request } from "./api";
import { GlassStyles } from "./components/liquid-glass/glass-layer";
import { LiquidButton, LiquidLink } from "./LiquidControls";
import "./style.css";

const pages = [
  ["overview", "Overview", Activity],
  ["dashboard", "Dashboard", LayoutDashboard],
  ["analysis", "Media analysis", ScanLine],
  ["engine", "ML Engine", Gauge],
  ["workbench", "Forensics workbench", SlidersHorizontal],
  ["provenance", "Provenance explorer", GitBranch],
  ["verify", "Verification", ShieldCheck],
  ["monitor", "System monitoring", Gauge],
  ["audit", "Audit history", History],
] as const;
function App() {
  const [route, setRoute] = useState(location.hash.slice(1) || "overview"),
    [auth, login] = useState(""), [localAccess, setLocalAccess] = useState(false);
  useEffect(() => {
    const change = () => {
      setRoute(location.hash.slice(1) || "overview");
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", change);
    request<{ role: string; local_access?: boolean }>("/session")
      .then((session) => { login(session.role); setLocalAccess(Boolean(session.local_access)); })
      .catch(() => {});
    return () => window.removeEventListener("hashchange", change);
  }, []);
  const [page, id] = route.split("/"),
    open = (id: string) => {
      location.hash = "provenance/" + id;
    };
  const name = pages.find((p) => p[0] === page)?.[1] || "Overview";
  return (
    <>
      <GlassStyles />
      <header>
        <a className="brand" href="#overview">
          <Aperture /> VeriStream
        </a>
        <span>Media forensics platform</span>
        {localAccess && <span>Local workspace · no password required</span>}
        {auth && !localAccess && (
          <LiquidButton
            onClick={async () => {
              await request("/logout", { method: "POST" });
              login("");
            }}
          >
            Sign out
          </LiquidButton>
        )}
      </header>
      <div className="shell">
        <nav aria-label="Workspace">
          <small>WORKSPACE</small>
          {pages.map(([key, title, Icon]) => (
            <LiquidLink
              key={key}
              aria-current={page === key ? "page" : undefined}
              href={"#" + key}
            >
              <Icon size={17} />
              {title}
            </LiquidLink>
          ))}
        </nav>
        <main>
          {page !== "overview" && <h1 className="pageTitle">{name}</h1>}
          {page === "overview" ? (
            <Overview />
          ) : page === "verify" ? (
            <Verify />
          ) : page === "workbench" ? (
            <Workbench />
          ) : !auth ? (
            <Login done={login} />
          ) : page === "analysis" ? (
            auth === "reviewer" ? (
              <p>
                Reviewer access is read-only. An analyst account is required to
                submit media.
              </p>
            ) : (
              <Analysis open={open} />
            )
          ) : page === "engine" ? (
            <Engine key={id} initial={id} />
          ) : page === "audit" ? (
            <Audit />
          ) : page === "monitor" ? (
            <Monitoring />
          ) : page === "provenance" && id ? (
            <RecordView key={id} id={id} />
          ) : (
            <>
              {page === "dashboard" && <Dashboard />}
              <Catalog open={open} />
            </>
          )}
        </main>
      </div>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
