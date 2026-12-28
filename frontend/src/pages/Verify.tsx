import { useEffect, useRef, useState } from "react";
import { useApp } from "../App";
import { Step, VerifyResult, verifyFile } from "../core/pipeline";
import { Credential, readCredential } from "../core/c2pa";
import { DropZone, Steps } from "../ui/components";
import { Report } from "../ui/Report";

const SAMPLES = [
  { file: "astronaut-edited.jpg", title: "Something was removed", note: "Astronaut portrait" },
  { file: "coffee-shared.jpg", title: "Sent through a chat app", note: "Espresso cup" },
  { file: "cat-cropped.jpg", title: "Cropped and re-saved", note: "Cat" },
  { file: "unregistered.jpg", title: "Never published", note: "Retina scan" },
];

async function sampleFile(name: string): Promise<File> {
  const res = await fetch(new URL(`samples/${name}`, location.href).toString());
  if (!res.ok) throw new Error("Sample not found");
  return new File([await res.blob()], name, { type: "image/jpeg" });
}

interface Done {
  r: VerifyResult;
  cred: Credential | null;
  credError: string;
}

export default function VerifyPage() {
  const { ledger, model, pending, setPending } = useApp();
  const [steps, setSteps] = useState<Step[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [done, setDone] = useState<Done | null>(null);
  const [copyUrl, setCopyUrl] = useState("");
  const job = useRef(0);

  async function run(file: File) {
    if (!ledger) return;
    const mine = ++job.current;
    setBusy(true);
    setError("");
    setDone(null);
    setSteps([]);
    setCopyUrl((old) => {
      if (old) URL.revokeObjectURL(old);
      return URL.createObjectURL(file);
    });
    window.scrollTo({ top: 0 });
    try {
      let credError = "";
      const [r, cred] = await Promise.all([
        verifyFile(file, ledger, (s) => mine === job.current && setSteps((p) => [...p, s])),
        readCredential(file).catch((e) => {
          credError = e instanceof Error ? e.message : String(e);
          return null;
        }),
      ]);
      if (mine === job.current) setDone({ r, cred, credError });
    } catch (e) {
      if (mine === job.current) setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (mine === job.current) setBusy(false);
    }
  }

  function reset() {
    job.current++;
    setBusy(false);
    setDone(null);
    setError("");
  }

  // The library can hand an image over to this page.
  useEffect(() => {
    if (!pending || !ledger) return;
    setPending(null);
    run(pending);
  }, [pending, ledger]);

  if (busy || done || error)
    return (
      <section className="band">
        <div className="wrap stack">
          <button className="btn ghost sm" onClick={reset}>← Check another image</button>
          {error && <div className="notice"><div><b>This image could not be checked.</b> {error}</div></div>}
          {done && <Report {...done} copyUrl={copyUrl} />}
          {busy && (
            <div className="result">
              <div className="frame"><img src={copyUrl} alt="The image being checked" /></div>
              <div>
                <h2 style={{ marginBottom: 20 }}>Checking your image</h2>
                <Steps steps={steps} pending={steps.length === 3 && !model.ready ? `Loading the recognition model, ${Math.round(model.progress * 100)}%` : "Working"} />
              </div>
            </div>
          )}
        </div>
      </section>
    );

  return (
    <>
      <section className="band">
        <div className="wrap split">
          <div>
            <h1>Find out where a photo came from, and if it was changed</h1>
            <p className="lead">
              VeriStream looks for a publisher's signature, finds the published original even when your copy was compressed or cropped, and marks what is different.
            </p>
            <p className="lead">Your image stays on this device.</p>
          </div>
          {ledger ? <DropZone onFile={run} /> : <div className="drop"><span className="spinner" /></div>}
        </div>
      </section>

      <section className="band tint">
        <div className="wrap">
          <h2>No photo to hand? Try one of these</h2>
          <div className="samples">
            {SAMPLES.map((s) => (
              <button key={s.file} className="sample" disabled={!ledger} onClick={async () => run(await sampleFile(s.file))}>
                <img src={`samples/${s.file}`} alt={s.note} loading="lazy" />
                <b>{s.title}</b>
                <small>{s.note}</small>
              </button>
            ))}
          </div>
        </div>
      </section>

      <section className="band">
        <div className="wrap grid g3">
          <div>
            <h3>Check a photo you received</h3>
            <p className="muted">Drop it above. You get a plain answer first, with the full evidence underneath.</p>
          </div>
          <div>
            <h3>Browse images from the source</h3>
            <p className="muted">See news photos signed by their publishers, and search official archives. <a href="#library">Open the library</a></p>
          </div>
          <div>
            <h3>Publish your own</h3>
            <p className="muted">Sign a photo before you share it, so others can check their copy against yours. <a href="#publish">Sign an image</a></p>
          </div>
        </div>
      </section>
    </>
  );
}
