import { createContext, useContext, useEffect, useState } from "react";
import { Ledger, connectLedger } from "./core/ledger";
import { Identity, loadIdentity } from "./core/identity";
import { loadModel, backend } from "./ml/embedder";
import { Logo, useHash } from "./ui/components";
import VerifyPage from "./pages/Verify";
import PublishPage from "./pages/Publish";
import LogPage from "./pages/Log";
import LabPage from "./pages/Lab";
import HowPage from "./pages/How";

interface Ctx {
  ledger: Ledger | null;
  identity: Identity | null;
  setIdentity: (i: Identity | null) => void;
  model: { ready: boolean; progress: number; error?: string; backend?: string };
  bump: () => void; // signal that the log changed
  version: number;
}

const AppCtx = createContext<Ctx>(null as unknown as Ctx);
export const useApp = () => useContext(AppCtx);

const NAV = [
  ["verify", "Verify"],
  ["publish", "Publish"],
  ["log", "Transparency log"],
  ["lab", "Model lab"],
  ["how", "How it works"],
] as const;

export default function App() {
  const [route] = useHash();
  const [ledger, setLedger] = useState<Ledger | null>(null);
  const [identity, setIdentity] = useState<Identity | null>(loadIdentity());
  const [model, setModel] = useState<Ctx["model"]>({ ready: false, progress: 0 });
  const [version, setVersion] = useState(0);

  useEffect(() => {
    connectLedger().then(setLedger);
    loadModel((p) => setModel((m) => ({ ...m, progress: p })))
      .then(() => setModel({ ready: true, progress: 1, backend: backend() }))
      .catch((e) => setModel({ ready: false, progress: 0, error: String(e?.message ?? e) }));
  }, []);

  const page = route.split("-")[0];
  const ctx: Ctx = { ledger, identity, setIdentity, model, bump: () => setVersion((v) => v + 1), version };

  return (
    <AppCtx.Provider value={ctx}>
      <header className="top">
        <div className="top-in">
          <a className="brand" href="#verify">
            <Logo />
            VeriStream
          </a>
          <nav className="nav" aria-label="Sections">
            {NAV.map(([id, label]) => (
              <a key={id} href={`#${id}`} aria-current={page === id ? "page" : undefined}>
                {label}
              </a>
            ))}
          </nav>
          <div className="status" title={model.error ?? ""}>
            <span className={`dot ${model.ready ? "ok" : model.error ? "" : "busy"}`} />
            <span className="label">
              {model.ready ? `Model ready (${model.backend})` : model.error ? "Model failed to load" : `Loading model ${Math.round(model.progress * 100)}%`}
            </span>
            <span className="pill">{ledger ? (ledger.mode === "server" ? "Server log" : "Browser log") : "Connecting…"}</span>
          </div>
        </div>
      </header>
      <main>
        {page === "publish" ? <PublishPage /> : page === "log" ? <LogPage /> : page === "lab" ? <LabPage /> : page === "how" ? <HowPage /> : <VerifyPage />}
      </main>
      <footer className="foot">
        <div className="wrap">
          <span>
            <b>VeriStream</b> · content credentials that survive the share button. Ed25519 · SHA-256 · RFC 9162 Merkle log · MobileNetV2 embeddings.
          </span>
          <span>All media is processed on this device. Only fingerprints and signatures reach the log.</span>
        </div>
      </footer>
    </AppCtx.Provider>
  );
}
