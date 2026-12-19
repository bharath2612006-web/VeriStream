// End to end flows. Each step is timed and recorded so the interface can show its work.
import { fromB64, fromHex, sha256File, toB64 } from "./bytes";
import { Fingerprint, commit, fingerprint } from "./fingerprint";
import { Candidate, Ledger, checkSubmission } from "./ledger";
import { Localization, localize } from "./localize";
import { LedgerRecord, Manifest, SignedTreeHead, entryBytes, manifestHash, signManifest, verifySTH } from "./manifest";
import { decodeImage, makePreview } from "./media";
import { leafHash, verifyConsistency, verifyInclusion } from "./merkle";
import { Raster, GRID, THUMB, COLOR } from "./imaging";
import { EMBED_DIM, Embedding, MODEL_NAME, embed, quantizeEmbedding } from "../ml/embedder";
import { Identity } from "./identity";

export interface Step {
  id: string;
  title: string;
  detail: string;
  ms: number;
  status: "ok" | "fail" | "info" | "warn";
}

export type OnStep = (s: Step) => void;

async function timed<T>(fn: () => Promise<T> | T): Promise<[T, number]> {
  const t = performance.now();
  const v = await fn();
  return [v, performance.now() - t];
}

export interface Analysis {
  file: { name: string; type: string; size: number };
  sha256: string;
  raster: Raster;
  fp: Fingerprint;
  emb: Embedding;
  embQ: Int8Array;
}

export async function analyze(file: File, step: OnStep): Promise<Analysis> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  const [sha256, t1] = await timed(() => sha256File(bytes));
  step({ id: "hash", title: "SHA-256 of the exact bytes", detail: sha256, ms: t1, status: "ok" });
  const [raster, t2] = await timed(() => decodeImage(file));
  step({ id: "decode", title: "Decoded pixels", detail: `${raster.width} × ${raster.height} RGBA`, ms: t2, status: "ok" });
  const [fp, t3] = await timed(() => fingerprint(raster));
  step({ id: "phash", title: "Perceptual hash (DCT)", detail: `${fp.phash}  ·  ${GRID}×${GRID} tile Merkle root ${fp.tileRoot.slice(0, 16)}…`, ms: t3, status: "ok" });
  const [emb, t4] = await timed(() => embed(raster));
  step({
    id: "embed",
    title: "CNN embedding (MobileNetV2)",
    detail: `${EMBED_DIM}-d vector · model sees: ${emb.labels.slice(0, 3).map((l) => `${l.label} ${(l.p * 100).toFixed(0)}%`).join(", ")}`,
    ms: t4,
    status: "ok",
  });
  return { file: { name: file.name, type: file.type, size: file.size }, sha256, raster, fp, emb, embQ: quantizeEmbedding(emb.vector) };
}

export interface Claim {
  title: string;
  caption: string;
  creator: string;
  source: string;
}

export interface PublishResult {
  analysis: Analysis;
  record: LedgerRecord;
  sth: SignedTreeHead;
  proof: string[];
  steps: Step[];
}

export async function publish(file: File, claim: Claim, id: Identity, ledger: Ledger, onStep: OnStep): Promise<PublishResult> {
  const steps: Step[] = [];
  const step = (s: Step) => {
    steps.push(s);
    onStep(s);
  };
  const a = await analyze(file, step);
  const preview = await makePreview(a.raster);
  const features = {
    embedding: toB64(new Uint8Array(a.embQ.buffer)),
    thumb: toB64(a.fp.thumb),
    color: toB64(a.fp.color),
    preview: toB64(preview),
  };
  const manifest: Manifest = {
    v: 1,
    type: "veristream/manifest",
    asset: { sha256: a.sha256, mime: file.type || "application/octet-stream", bytes: file.size, width: a.raster.width, height: a.raster.height, name: file.name },
    fingerprints: {
      phash: a.fp.phash,
      embedding: { model: MODEL_NAME, dim: EMBED_DIM, sha256: commit(a.embQ) },
      tiles: { grid: GRID, thumb: THUMB, root: a.fp.tileRoot },
      color_sha256: commit(a.fp.color),
      preview_sha256: commit(preview),
    },
    claim: { ...claim, created_at: new Date().toISOString() },
    publisher: { name: id.name, key: id.publicKey },
  };
  const [signature, t5] = await timed(() => signManifest(manifest, fromHex(id.secretKey)));
  step({ id: "sign", title: "Ed25519 signature over canonical JSON", detail: signature, ms: t5, status: "ok" });
  const [record, t6] = await timed(() => ledger.submit({ manifest, signature, features }));
  step({ id: "log", title: "Appended to transparency log", detail: `Entry #${record.index} · leaf ${toHexLeaf(record)}`, ms: t6, status: "ok" });
  const sth = await ledger.head();
  const proof = await ledger.inclusion(record.index, sth.tree_size);
  const ok = verifyInclusion(record.index, sth.tree_size, leafHash(entryBytes(record.entry)), proof.map(fromHex), fromHex(sth.root_hash));
  step({
    id: "proof",
    title: "Inclusion proof checked against signed tree head",
    detail: `${proof.length} sibling hashes → root ${sth.root_hash.slice(0, 16)}… (tree size ${sth.tree_size})`,
    ms: 0,
    status: ok ? "ok" : "fail",
  });
  return { analysis: a, record, sth, proof, steps };
}

const toHexLeaf = (r: LedgerRecord) => {
  const h = leafHash(entryBytes(r.entry));
  return Array.from(h.slice(0, 8), (b) => b.toString(16).padStart(2, "0")).join("") + "…";
};

/** Thresholds chosen from the robustness lab (see docs/MACHINE_LEARNING.md). */
export const MATCH_COSINE = 0.65;
export const MATCH_HAMMING = 10;

export type VerdictKind = "original" | "reencoded" | "modified" | "unknown" | "invalid";

export interface Checks {
  signature: boolean;
  commitments: string | null;
  sth: boolean;
  inclusion: boolean;
  consistency: { checked: boolean; ok: boolean; from?: number; to?: number };
}

export interface VerifyResult {
  verdict: VerdictKind;
  headline: string;
  summary: string;
  analysis: Analysis;
  candidates: Candidate[];
  record?: LedgerRecord;
  match?: Candidate;
  checks?: Checks;
  sth?: SignedTreeHead;
  proof?: string[];
  localization?: Localization;
  transforms: string[];
  steps: Step[];
}

const WITNESS = "veristream.witness.v1";

/** The client acts as a witness: it remembers the last tree head it saw and demands proof the log only grew. */
export async function witness(ledger: Ledger, sth: SignedTreeHead): Promise<Checks["consistency"]> {
  let prev: SignedTreeHead | null = null;
  try {
    prev = JSON.parse(localStorage.getItem(WITNESS + ledger.mode) || "null");
  } catch {
    prev = null;
  }
  let result: Checks["consistency"] = { checked: false, ok: true };
  if (prev && prev.log_key === sth.log_key && prev.tree_size > 0 && prev.tree_size <= sth.tree_size) {
    const proof = prev.tree_size === sth.tree_size ? [] : await ledger.consistency(prev.tree_size, sth.tree_size);
    const ok = verifyConsistency(prev.tree_size, sth.tree_size, fromHex(prev.root_hash), fromHex(sth.root_hash), proof.map(fromHex));
    result = { checked: true, ok, from: prev.tree_size, to: sth.tree_size };
  } else if (prev && prev.log_key === sth.log_key && prev.tree_size > sth.tree_size) {
    result = { checked: true, ok: false, from: prev.tree_size, to: sth.tree_size };
  }
  if (result.ok) {
    try {
      localStorage.setItem(WITNESS + ledger.mode, JSON.stringify(sth));
    } catch {
      /* ignore */
    }
  }
  return result;
}

export async function verifyRecord(record: LedgerRecord, ledger: Ledger) {
  const problem = checkSubmission({ manifest: record.manifest, signature: record.entry.signature, features: record.features });
  const signature = !problem?.startsWith("Signature");
  const hashOk = manifestHash(record.manifest) === record.entry.manifest_sha256 && record.entry.key === record.manifest.publisher.key;
  const sth = await ledger.head();
  const proof = await ledger.inclusion(record.index, sth.tree_size);
  const inclusion = verifyInclusion(record.index, sth.tree_size, leafHash(entryBytes(record.entry)), proof.map(fromHex), fromHex(sth.root_hash));
  const consistency = await witness(ledger, sth);
  const checks: Checks = {
    signature,
    commitments: !hashOk ? "Manifest differs from the logged entry" : signature ? problem : null,
    sth: verifySTH(sth),
    inclusion,
    consistency,
  };
  return { checks, sth, proof };
}

export async function verifyFile(file: File, ledger: Ledger, onStep: OnStep): Promise<VerifyResult> {
  const steps: Step[] = [];
  const step = (s: Step) => {
    steps.push(s);
    onStep(s);
  };
  const a = await analyze(file, step);
  const [exact, t1] = await timed(() => ledger.findExact(a.sha256));
  step({ id: "exact", title: "Exact-match lookup (hard binding)", detail: exact ? `Bit-for-bit match: entry #${exact.index}` : "No credential has these exact bytes", ms: t1, status: exact ? "ok" : "info" });
  const [candidates, t2] = await timed(() => ledger.search(a.embQ, a.fp.phash, 5));
  const best = candidates[0];
  step({
    id: "search",
    title: "Nearest-neighbour search (soft binding)",
    detail: best ? `Best cosine ${best.cosine.toFixed(3)} with entry #${best.index} · pHash distance ${best.hamming}/64` : "Log is empty",
    ms: t2,
    status: "info",
  });
  const transforms: string[] = [];
  let match: Candidate | undefined = exact ? candidates.find((c) => c.index === exact.index) ?? { index: exact.index, cosine: 1, hamming: 0 } : undefined;
  if (!match && best && (best.cosine >= MATCH_COSINE || best.hamming <= MATCH_HAMMING)) match = best;
  if (!match) {
    return {
      verdict: "unknown",
      headline: "No content credential found",
      summary:
        "Nothing in the transparency log matches this image, exactly or visually. That does not make it fake; it means no publisher has vouched for it here, so its origin cannot be confirmed.",
      analysis: a,
      candidates,
      transforms,
      steps,
    };
  }
  const record = exact ?? (await ledger.get(match.index));
  const [{ checks, sth, proof }, t3] = await timed(() => verifyRecord(record, ledger));
  step({
    id: "crypto",
    title: "Signature, commitments and log proofs",
    detail: `Ed25519 ${checks.signature ? "valid" : "INVALID"} · commitments ${checks.commitments ? "BROKEN" : "intact"} · tree head ${checks.sth ? "signed" : "BAD"} · inclusion ${checks.inclusion ? "proven" : "FAILED"}${checks.consistency.checked ? ` · log append-only ${checks.consistency.from}→${checks.consistency.to} ${checks.consistency.ok ? "proven" : "VIOLATED"}` : ""}`,
    ms: t3,
    status: checks.signature && !checks.commitments && checks.sth && checks.inclusion && checks.consistency.ok ? "ok" : "fail",
  });
  const cryptoOk = checks.signature && !checks.commitments && checks.sth && checks.inclusion && checks.consistency.ok;
  const base = { analysis: a, candidates, record, match, checks, sth, proof, transforms, steps };
  if (!cryptoOk)
    return {
      ...base,
      verdict: "invalid",
      headline: "Credential failed verification",
      summary: "A matching record exists, but its signature, commitments or log proof did not check out. Treat the record as untrustworthy.",
    };
  if (exact)
    return {
      ...base,
      verdict: "original",
      headline: "Authentic original",
      summary: `These are exactly the bytes ${record.manifest.publisher.name} signed. Every pixel is as published.`,
    };
  const [loc, t4] = await timed(() =>
    localize(fromB64(record.features.thumb), fromB64(record.features.color), record.manifest.asset.width, record.manifest.asset.height, a.fp.gray, a.fp.color),
  );
  step({
    id: "localize",
    title: "Tamper localization against signed tiles",
    detail: `Alignment NCC ${loc.alignment.ncc.toFixed(3)} · ${(loc.changedFraction * 100).toFixed(1)}% of tiles differ · ${loc.regions.length} region(s)`,
    ms: t4,
    status: loc.regions.length ? "warn" : "ok",
  });
  const o = record.manifest.asset;
  if (a.raster.width !== o.width || a.raster.height !== o.height) transforms.push(`Dimensions changed from ${o.width}×${o.height} to ${a.raster.width}×${a.raster.height}`);
  if (loc.alignment.cropped) transforms.push(`Cropped to ${Math.round(loc.alignment.box.w * 100)}% × ${Math.round(loc.alignment.box.h * 100)}% of the original frame`);
  if (Math.abs(loc.gain - 1) > 0.06 || Math.abs(loc.offset) > 8) transforms.push(`Brightness or contrast adjusted (gain ${loc.gain.toFixed(2)}, offset ${loc.offset.toFixed(0)})`);
  if (loc.colorShift > 6 && !loc.regions.length) transforms.push("Colour balance shifted");
  if (file.size !== o.bytes || file.type !== o.mime) transforms.push(`Re-encoded (${(file.size / 1024).toFixed(0)} KB ${file.type || "unknown type"} vs ${(o.bytes / 1024).toFixed(0)} KB ${o.mime})`);
  if (loc.regions.length && loc.changedFraction > 0.004)
    return {
      ...base,
      localization: loc,
      verdict: "modified",
      headline: "Modified copy of a signed original",
      summary: `This image derives from a credential signed by ${record.manifest.publisher.name}, but ${loc.regions.length === 1 ? "one region has" : `${loc.regions.length} regions have`} been altered. The highlighted areas do not match what was signed.`,
    };
  return {
    ...base,
    localization: loc,
    verdict: "reencoded",
    headline: "Authentic content, re-encoded",
    summary: `The bytes differ, but the picture matches what ${record.manifest.publisher.name} signed. Only global changes were found, the kind that sharing apps make.`,
  };
}

export { COLOR };
