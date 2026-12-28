import { FormEvent, ReactNode, useEffect, useRef, useState } from "react";
import { useApp } from "../App";
import { ARCHIVES, ArchiveId, ArchiveImage, searchArchive } from "../core/archives";
import { Credential, readCredential } from "../core/c2pa";
import { Comparison, compareImages } from "../core/compare";
import { fetchImage } from "../core/media-source";
import { credentialOutcome } from "../core/outcome";
import { SIGNED, SignedImage } from "../core/signed";
import { DropZone, Icon } from "../ui/components";
import { CredentialFacts, Fold, Overlay } from "../ui/Report";

const ALL = Object.keys(ARCHIVES) as ArchiveId[];
const IDEAS = ["Apollo 11", "Hurricane", "Migrant Mother", "Monet"];

export default function LibraryPage() {
  const [signed, setSigned] = useState<SignedImage | null>(null);
  const [official, setOfficial] = useState<ArchiveImage | null>(null);
  return (
    <>
      <section className="band">
        <div className="wrap">
          <h1>Photos straight from their publishers</h1>
          <p className="lead">Open a signed news photo to check its signature, or search official archives and compare a copy you received with the real one.</p>
          <h2 style={{ marginTop: 44 }}>Signed news photos</h2>
          <p className="muted" style={{ marginTop: 8, maxWidth: "70ch" }}>
            Each file carries the publisher's own digital signature (C2PA Content Credentials). These are sample files that news organisations supplied to{" "}
            <a href="https://iptc.org/media-provenance/sample-content/" target="_blank" rel="noreferrer">IPTC, the news industry's standards body</a>.
          </p>
          <div className="shots">
            {SIGNED.map((s) => (
              <button key={s.url} className="shot" onClick={() => setSigned(s)}>
                <img src={s.thumb} alt="" loading="lazy" />
                <b>{s.title}</b>
                <small>{s.confirmed ? Icon.shield : Icon.question} {s.confirmed ? `Signed by ${s.publisher}` : `${s.publisher}, signer not confirmed`}</small>
              </button>
            ))}
          </div>
        </div>
      </section>
      <Archives onOpen={setOfficial} />
      {signed && <SignedSheet image={signed} onClose={() => setSigned(null)} />}
      {official && <OfficialSheet image={official} onClose={() => setOfficial(null)} />}
    </>
  );
}

function Archives({ onOpen }: { onOpen: (i: ArchiveImage) => void }) {
  const [text, setText] = useState(IDEAS[0]);
  const [query, setQuery] = useState(IDEAS[0]);
  const [source, setSource] = useState<ArchiveId | "all">("all");
  const [page, setPage] = useState(1);
  const [items, setItems] = useState<ArchiveImage[]>([]);
  const [failed, setFailed] = useState<ArchiveId[]>([]);
  const [waiting, setWaiting] = useState<ArchiveId[]>([]);
  const open = waiting.length;

  useEffect(() => {
    const ctl = new AbortController();
    const ids = source === "all" ? ALL : [source];
    setFailed([]);
    setWaiting(ids);
    if (page === 1) setItems([]);
    ids.forEach(async (id) => {
      try {
        const found = await searchArchive(id, query, page, ctl.signal);
        // Appended as they arrive: the archives differ a lot in speed, and nothing should jump while someone is looking.
        if (!ctl.signal.aborted) setItems((old) => [...old, ...found.filter((x) => !old.some((o) => o.id === x.id))]);
      } catch {
        if (!ctl.signal.aborted) setFailed((f) => [...f, id]);
      }
      if (!ctl.signal.aborted) setWaiting((w) => w.filter((x) => x !== id));
    });
    return () => ctl.abort();
  }, [query, source, page]);

  const search = (q: string) => {
    if (!q.trim()) return;
    setText(q);
    setPage(1);
    setQuery(q.trim());
  };

  return (
    <section className="band tint">
      <div className="wrap">
        <h2>Official archives</h2>
        <p className="muted" style={{ marginTop: 8, maxWidth: "70ch" }}>
          Live results from each institution's own collection. Most are not digitally signed, but they come directly from the source, so you can compare your copy with them.
        </p>
        <form className="searchbar" role="search" onSubmit={(e: FormEvent) => (e.preventDefault(), search(text))}>
          <input id="archive-search" type="text" aria-label="Search official archives" value={text} onChange={(e) => setText(e.target.value)} />
          <button className="btn">Search</button>
        </form>
        <p className="small muted" style={{ marginTop: 10 }}>
          Try {IDEAS.map((q, i) => <span key={q}>{i > 0 && ", "}<a href="#library" onClick={(e) => (e.preventDefault(), search(q))}>{q}</a></span>)}
        </p>
        <div className="chips" role="group" aria-label="Archive">
          {(["all", ...ALL] as const).map((id) => (
            <button key={id} className="chip" aria-pressed={source === id} onClick={() => (setSource(id), setPage(1))}>
              {id === "all" ? "All archives" : ARCHIVES[id].name}
            </button>
          ))}
        </div>
        {items.length > 0 && (
          <div className="shots">
            {items.map((i) => (
              <button key={i.id} className="shot" onClick={() => onOpen(i)}>
                <img src={i.thumb} alt="" loading="lazy" />
                <b>{i.title}</b>
                <small>{[ARCHIVES[i.archive].name, i.date].filter(Boolean).join(", ")}</small>
              </button>
            ))}
          </div>
        )}
        <div aria-live="polite">
          {open > 0 && <p className="failed"><span className="spinner" /> Searching {waiting.map((w) => ARCHIVES[w].name).join(", ")}…</p>}
          {!open && !items.length && failed.length === 0 && <p className="failed">No images found for “{query}”. Try fewer or different words.</p>}
          {failed.length > 0 && <p className="failed">{failed.map((f) => ARCHIVES[f].name).join(", ")} did not respond. Search again to retry.</p>}
        </div>
        {!open && items.length > 0 && <button className="btn ghost" style={{ marginTop: 28 }} onClick={() => setPage((p) => p + 1)}>Show more</button>}
      </div>
    </section>
  );
}

function Sheet({ onClose, label, children }: { onClose: () => void; label: string; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => ref.current?.showModal(), []);
  return (
    <dialog ref={ref} className="sheet" aria-label={label} onClose={onClose} onClick={(e) => e.target === ref.current && ref.current?.close()}>
      <div className="sheet-top"><button className="btn ghost sm" onClick={() => ref.current?.close()}>Close</button></div>
      {children}
    </dialog>
  );
}

function SignedSheet({ image, onClose }: { image: SignedImage; onClose: () => void }) {
  const { setPending } = useApp();
  const [file, setFile] = useState<File | null>(null);
  const [cred, setCred] = useState<Credential | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    const ctl = new AbortController();
    (async () => {
      const blob = await fetchImage(image.url, ctl.signal);
      const f = new File([blob], decodeURIComponent(image.url.split("/").pop()!), { type: blob.type });
      const c = await readCredential(f);
      if (ctl.signal.aborted) return;
      setFile(f);
      if (c) setCred(c);
      else setError("The file arrived without a signature.");
    })().catch((e) => !ctl.signal.aborted && setError(e instanceof Error ? e.message : String(e)));
    return () => ctl.abort();
  }, [image]);
  const o = cred && credentialOutcome(cred);
  return (
    <Sheet onClose={onClose} label={image.title}>
      <div className="sheet-in">
        <div className="frame"><img src={image.thumb} alt={image.title} /></div>
        <div className="stack">
          <h2>{image.title}</h2>
          <p className="muted">{image.publisher}. Photo: {image.credit}</p>
          {o ? (
            <div className={`signal ${o.tone}`} role="status">{o.tone === "ok" ? Icon.check : Icon.alert}<div><b>{o.headline}</b><span>{o.summary}</span></div></div>
          ) : error ? (
            <div className="notice"><div><b>The signature could not be checked.</b> {error}</div></div>
          ) : (
            <div className="signal"><span className="spinner" /><div><b>Checking the signature</b><span>Downloading the full file ({image.size}) and validating it on your device.</span></div></div>
          )}
          {cred && <Fold title="Signature details"><CredentialFacts c={cred} /></Fold>}
          <div className="row">
            <button className="btn" disabled={!file} onClick={() => { setPending(file); location.hash = "verify"; }}>Run the full check</button>
            <a className="btn ghost" href={image.url} target="_blank" rel="noreferrer">Open the file</a>
          </div>
        </div>
      </div>
    </Sheet>
  );
}

const COMPARED = {
  same: ["ok", "Your copy shows the same picture", "It may be smaller or re-compressed, but no part of the picture was changed."],
  changed: ["bad", "Your copy has been changed", "The marked areas are different from the official image."],
  different: ["warn", "This is a different picture", "Your image does not look like a copy of this one."],
} as const;

function OfficialSheet({ image, onClose }: { image: ArchiveImage; onClose: () => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [copy, setCopy] = useState<{ url: string; c: Comparison } | null>(null);
  async function compare(f: File) {
    setBusy(true);
    setError("");
    setCopy(null);
    try {
      setCopy({ c: await compareImages(await fetchImage(image.full), f), url: URL.createObjectURL(f) });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }
  const says = copy && COMPARED[copy.c.verdict];
  return (
    <Sheet onClose={onClose} label={image.title}>
      <div className="sheet-in">
        <div className="stack">
          {copy && (
            <>
              <p className="muted small">Your copy</p>
              <Overlay src={copy.url} loc={copy.c.verdict === "changed" ? copy.c.localization : undefined} frame="copy" />
            </>
          )}
          {copy && <p className="muted small">Official image</p>}
          <div className="frame"><img src={image.full} alt={image.title} /></div>
        </div>
        <div className="stack">
          <h2>{image.title}</h2>
          <dl className="kv">
            <dt>Source</dt><dd>{ARCHIVES[image.archive].name}</dd>
            <dt>Credit</dt><dd>{image.credit}</dd>
            {image.date && <><dt>Date</dt><dd>{image.date}</dd></>}
            <dt>Rights</dt><dd>{image.rights}</dd>
          </dl>
          {image.description && image.description !== image.title && <p className="muted small clamp">{image.description}</p>}
          <a href={image.page} target="_blank" rel="noreferrer">See the official record</a>
          <hr className="sep" />
          <h3>Received a copy of this photo?</h3>
          {says && <div className={`signal ${says[0]}`} role="status">{says[0] === "ok" ? Icon.check : Icon.alert}<div><b>{says[1]}</b><span>{says[2]}</span></div></div>}
          {error && <div className="notice"><div><b>The comparison did not work.</b> {error}</div></div>}
          {busy ? <p><span className="spinner" /> Comparing…</p> : <DropZone compact label={copy ? "Compare another copy" : "Drop your copy to compare"} onFile={compare} />}
        </div>
      </div>
    </Sheet>
  );
}
