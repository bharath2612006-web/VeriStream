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
import LibraryPage from "./pages/Library";

interface Ctx {
  ledger: Ledger | null;
  identity: Identity | null;
  setIdentity: (i: Identity | null) => void;
  model: { ready: boolean; progress: number; error?: string; backend?: string };
  bump: () => void; // signal that the log changed
  version: number;
  pending: File | null; // an image another page wants checked
  setPending: (f: File | null) => void;
}

const AppCtx = createContext<Ctx>(null as unknown as Ctx);
export const useApp = () => useContext(AppCtx);

const NAV = [
  ["verify", "Check"],
  ["library", "Library"],
  ["publish", "Publish"],
  ["how", "How it works"],
] as const;

const LEARN = [
  ["how", "Overview"],
  ["log", "Public log"],
  ["lab", "AI model"],
] as const;

export default function App() {
  const [route] = useHash();
  const [ledger, setLedger] = useState<Ledger | null>(null);
  const [identity, setIdentity] = useState<Identity | null>(loadIdentity());
  const [model, setModel] = useState<Ctx["model"]>({ ready: false, progress: 0 });
  const [version, setVersion] = useState(0);
  const [pending, setPending] = useState<File | null>(null);

  useEffect(() => {
    connectLedger().then(setLedger);
    loadModel((p) => setModel((m) => ({ ...m, progress: p })))
      .then(() => setModel({ ready: true, progress: 1, backend: backend() }))
      .catch((e) => setModel({ ready: false, progress: 0, error: String(e?.message ?? e) }));
  }, []);

  const page = route.split("-")[0];
  const learning = LEARN.some(([id]) => id === page);
  const ctx: Ctx = { ledger, identity, setIdentity, model, bump: () => setVersion((v) => v + 1), version, pending, setPending };

  return (
    <AppCtx.Provider value={ctx}>
      <header className="top">
        <div className="top-in">
          <a className="brand" href="#verify">
            <Logo />
            VeriStream
          </a>
          <nav className="nav" aria-label="Main">
            {NAV.map(([id, label]) => (
              <a key={id} href={`#${id}`} aria-current={page === id || (id === "how" && learning) ? "page" : undefined}>
                {label}
              </a>
            ))}
          </nav>
        </div>
      </header>
      <main>
        {learning && (
          <div className="wrap">
            <nav className="subnav" aria-label="How it works">
              {LEARN.map(([id, label]) => (
                <a key={id} href={`#${id}`} aria-current={page === id ? "page" : undefined}>
                  {label}
                </a>
              ))}
            </nav>
          </div>
        )}
        {page === "publish" ? <PublishPage /> : page === "library" ? <LibraryPage /> : page === "log" ? <LogPage /> : page === "lab" ? <LabPage /> : page === "how" ? <HowPage /> : <VerifyPage />}
      </main>
      <footer className="foot">
        <div className="wrap">
          <span>Images are checked on your device and never uploaded.</span>
          <span className="status" title={model.error ?? ""}>
            <span className={`dot ${model.ready ? "ok" : model.error ? "" : "busy"}`} />
            {model.ready ? "Recognition model ready" : model.error ? "Recognition model failed to load" : `Loading recognition model, ${Math.round(model.progress * 100)}%`}
            {ledger && (ledger.mode === "server" ? " · shared server log" : " · demo log, stored in this browser")}
          </span>
        </div>
      </footer>
    </AppCtx.Provider>
  );
}
