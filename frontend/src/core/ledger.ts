// Two interchangeable transparency logs: the FastAPI service, and an in-browser log used by the
// static hosted demo. Both expose the same RFC 9162 operations, and clients verify every answer.
import { Bytes, fromB64, fromHex, toB64, toHex } from "./bytes";
import { Features, LedgerRecord, LogEntry, Manifest, SignedTreeHead, entryBytes, manifestHash, signSTH, verifyManifest } from "./manifest";
import { consistencyProof, inclusionProof, leafHash, rootFromLeafHashes } from "./merkle";
import { generateKeyPair, keyPairFromSeed } from "./signing";
import { cosine, dequantizeEmbedding } from "../ml/embedder";
import { hamming } from "./imaging";
import { commit, tileLeavesOf } from "./fingerprint";

export interface Candidate {
  index: number;
  cosine: number;
  hamming: number;
}

export interface Submission {
  manifest: Manifest;
  signature: string;
  features: Features;
}

export interface Ledger {
  readonly mode: "server" | "browser";
  head(): Promise<SignedTreeHead>;
  submit(s: Submission): Promise<LedgerRecord>;
  get(index: number): Promise<LedgerRecord>;
  list(offset: number, limit: number): Promise<LedgerRecord[]>;
  findExact(sha256: string): Promise<LedgerRecord | null>;
  search(embedding: Int8Array, phash: string, k?: number): Promise<Candidate[]>;
  inclusion(index: number, treeSize: number): Promise<string[]>;
  consistency(first: number, second: number): Promise<string[]>;
}

/** Checks a submission the way the server does. The log never sees media, only commitments. */
export function checkSubmission(s: Submission): string | null {
  if (!verifyManifest(s.manifest, s.signature)) return "Signature does not verify against the publisher key";
  const f = s.manifest.fingerprints;
  if (commit(fromB64(s.features.embedding)) !== f.embedding.sha256) return "Embedding does not match its commitment";
  if (commit(fromB64(s.features.color)) !== f.color_sha256) return "Colour thumbnail does not match its commitment";
  if (commit(fromB64(s.features.preview)) !== f.preview_sha256) return "Preview does not match its commitment";
  if (toHex(rootFromLeafHashes(tileLeavesOf(fromB64(s.features.thumb)))) !== f.tiles.root) return "Tile Merkle root does not match";
  return null;
}

const STORE = "veristream.browser-log.v1";

interface Persisted {
  logSeed: string;
  records: LedgerRecord[];
}

function load(): Persisted | null {
  try {
    const raw = localStorage.getItem(STORE);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

/**
 * A complete transparency log running in this tab. It signs tree heads with a log key generated
 * in this browser. Seed records (signed in advance by the demo publisher) are appended first.
 */
export class BrowserLedger implements Ledger {
  readonly mode = "browser" as const;
  private records: LedgerRecord[] = [];
  private leaves: Bytes[] = [];
  private logKey: { secretKey: Bytes; publicKey: Bytes };
  private embeddings: Float32Array[] = [];

  constructor(seed: LedgerRecord[]) {
    const saved = load();
    this.logKey = saved ? keyPairFromSeed(fromHex(saved.logSeed)) : generateKeyPair();
    const records = saved?.records?.length ? saved.records : seed;
    for (const r of records) this.append(r);
    // New seed entries shipped after this browser saved its log are appended once.
    const known = new Set(this.records.map((r) => r.entry.manifest_sha256));
    for (const r of seed) if (!known.has(r.entry.manifest_sha256)) this.append({ ...r });
    this.persist();
  }

  private append(r: LedgerRecord) {
    r.index = this.records.length;
    this.records.push(r);
    this.leaves.push(leafHash(entryBytes(r.entry)));
    this.embeddings.push(dequantizeEmbedding(new Int8Array(fromB64(r.features.embedding).buffer)));
  }

  private persist() {
    try {
      localStorage.setItem(STORE, JSON.stringify({ logSeed: toHex(this.logKey.secretKey), records: this.records }));
    } catch {
      /* storage full or unavailable: the log still works for this visit */
    }
  }

  async head(): Promise<SignedTreeHead> {
    return signSTH(
      { tree_size: this.leaves.length, root_hash: toHex(rootFromLeafHashes(this.leaves)), timestamp: Date.now(), log_key: toHex(this.logKey.publicKey) },
      this.logKey.secretKey,
    );
  }

  async submit(s: Submission): Promise<LedgerRecord> {
    const problem = checkSubmission(s);
    if (problem) throw new Error(problem);
    const entry: LogEntry = { v: 1, manifest_sha256: manifestHash(s.manifest), signature: s.signature, key: s.manifest.publisher.key, logged_at: Date.now() };
    if (this.records.some((r) => r.entry.manifest_sha256 === entry.manifest_sha256)) throw new Error("This exact credential is already in the log");
    const record: LedgerRecord = { index: 0, entry, manifest: s.manifest, features: s.features };
    this.append(record);
    this.persist();
    return record;
  }

  async get(index: number) {
    const r = this.records[index];
    if (!r) throw new Error("No such entry");
    return r;
  }

  async list(offset: number, limit: number) {
    return this.records.slice(offset, offset + limit);
  }

  async findExact(sha256: string) {
    return this.records.find((r) => r.manifest.asset.sha256 === sha256) ?? null;
  }

  async search(embedding: Int8Array, phash: string, k = 5): Promise<Candidate[]> {
    const q = dequantizeEmbedding(embedding);
    return this.records
      .map((r, i) => ({ index: i, cosine: cosine(q, this.embeddings[i]), hamming: hamming(phash, r.manifest.fingerprints.phash) }))
      .sort((a, b) => b.cosine - a.cosine)
      .slice(0, k);
  }

  async inclusion(index: number, treeSize: number) {
    return inclusionProof(this.leaves.slice(0, treeSize), index).map(toHex);
  }

  async consistency(first: number, second: number) {
    return consistencyProof(this.leaves.slice(0, second), first).map(toHex);
  }

  reset(seed: LedgerRecord[]) {
    try {
      localStorage.removeItem(STORE);
    } catch {
      /* ignore */
    }
    this.records = [];
    this.leaves = [];
    this.embeddings = [];
    for (const r of seed) this.append({ ...r });
    this.persist();
  }
}

/** The FastAPI transparency log service. */
export class ServerLedger implements Ledger {
  readonly mode = "server" as const;
  constructor(private base = "/api/v1") {}

  private async call<T>(path: string, init?: RequestInit): Promise<T> {
    const res = await fetch(this.base + path, { headers: { "content-type": "application/json" }, ...init });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `${res.status} ${res.statusText}`);
    }
    return res.json();
  }

  head() {
    return this.call<SignedTreeHead>("/log/sth");
  }
  submit(s: Submission) {
    return this.call<LedgerRecord>("/entries", { method: "POST", body: JSON.stringify(s) });
  }
  get(index: number) {
    return this.call<LedgerRecord>(`/entries/${index}`);
  }
  list(offset: number, limit: number) {
    return this.call<LedgerRecord[]>(`/entries?offset=${offset}&limit=${limit}`);
  }
  async findExact(sha256: string) {
    const r = await this.call<{ record: LedgerRecord | null }>(`/entries/by-sha256/${sha256}`);
    return r.record;
  }
  search(embedding: Int8Array, phash: string, k = 5) {
    return this.call<Candidate[]>("/search", {
      method: "POST",
      body: JSON.stringify({ embedding: toB64(new Uint8Array(embedding.buffer)), phash, k }),
    });
  }
  async inclusion(index: number, treeSize: number) {
    return (await this.call<{ proof: string[] }>(`/log/proof/inclusion?index=${index}&tree_size=${treeSize}`)).proof;
  }
  async consistency(first: number, second: number) {
    return (await this.call<{ proof: string[] }>(`/log/proof/consistency?first=${first}&second=${second}`)).proof;
  }
}

/** Use the API when it answers; otherwise run the whole log in the browser. */
export async function connectLedger(): Promise<Ledger> {
  try {
    const res = await fetch("/api/v1/health", { signal: AbortSignal.timeout(1500) });
    if (res.ok && (await res.json()).service === "veristream") return new ServerLedger();
  } catch {
    /* static hosting */
  }
  let seed: LedgerRecord[] = [];
  try {
    const res = await fetch(new URL("seed.json", location.href).toString());
    if (res.ok) seed = await res.json();
  } catch {
    /* no seed */
  }
  return new BrowserLedger(seed);
}
