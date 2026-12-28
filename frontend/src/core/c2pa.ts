// Reads C2PA Content Credentials: the signed manifests that news publishers, cameras and editing
// tools embed in an image file. Validation is done by the official c2pa-rs engine compiled to
// WebAssembly; this module decides which certificates to trust and turns the result into plain facts.
import type { ManifestStore } from "@contentauth/c2pa-web";

export type CredentialStatus =
  | "trusted" // intact, and the signer's certificate is on a trust list
  | "unlisted" // intact, but we cannot vouch for who the signer is
  | "expired" // intact, but the certificate has lapsed and there is no trusted timestamp
  | "tampered"; // the file or its credential changed after signing

export interface Credential {
  status: CredentialStatus;
  list: "news" | "c2pa" | null; // which trust list vouches for the signer
  signer: string;
  certificate: string;
  algorithm: string;
  signedAt: string | null;
  tool: string;
  title: string;
  creator: string;
  actions: string[];
  aiGenerated: boolean;
  codes: string[]; // the validator's own failure codes
}

/** JPEG, PNG and WebP all carry the manifest in a JUMBF box labelled "c2pa". Lets us skip a 9 MB download for ordinary images. */
export function mayHaveCredential(bytes: Uint8Array): boolean {
  for (let i = bytes.indexOf(0x63); i !== -1 && i + 3 < bytes.length; i = bytes.indexOf(0x63, i + 1))
    if (bytes[i + 1] === 0x32 && bytes[i + 2] === 0x70 && bytes[i + 3] === 0x61) return true;
  return false;
}

const IDENTITY_ONLY = new Set(["signingCredential.untrusted", "signingCredential.expired", "timeStamp.untrusted", "signingCredential.ocsp.inaccessible"]);

const ACTIONS: Record<string, string> = {
  "c2pa.created": "Created",
  "c2pa.opened": "Opened",
  "c2pa.edited": "Edited",
  "c2pa.cropped": "Cropped",
  "c2pa.resized": "Resized",
  "c2pa.color_adjustments": "Colours adjusted",
  "c2pa.converted": "Converted to another format",
  "c2pa.placed": "Combined with another image",
  "c2pa.published": "Published",
  "c2pa.transcoded": "Re-encoded",
  "c2pa.repackaged": "Repackaged",
  "c2pa.drawing": "Drawn on",
  "c2pa.filtered": "Filter applied",
  "c2pa.orientation": "Rotated or flipped",
  "c2pa.redacted": "Information removed",
};

/** Pure interpretation of the validator's report, so it can be tested without WebAssembly. */
export function interpret(store: ManifestStore, list: Credential["list"]): Credential | null {
  const s = store as any;
  const m = s.manifests?.[s.active_manifest];
  if (!m) return null;
  // Problems inside older ingredients do not say anything about this file, so only the active manifest counts.
  const failures: { code: string }[] = s.validation_results?.activeManifest?.failure ?? s.validation_status ?? [];
  const codes = [...new Set(failures.map((f) => f.code))];
  const broken = codes.some((c) => !IDENTITY_ONLY.has(c) && !c.startsWith("cawg."));
  const status: CredentialStatus = broken ? "tampered" : s.validation_state === "Trusted" ? "trusted" : codes.includes("signingCredential.expired") ? "expired" : "unlisted";

  const assertions: { label: string; data: any }[] = m.assertions ?? [];
  const actions: any[] = assertions.filter((a) => a.label.startsWith("c2pa.actions")).flatMap((a) => a.data?.actions ?? []);
  const work = assertions.find((a) => a.label.startsWith("stds.schema-org.CreativeWork"))?.data;
  const exif = assertions.filter((a) => a.label.startsWith("stds.exif") || a.label.startsWith("stds.iptc") || a.label.startsWith("c2pa.metadata")).map((a) => a.data ?? {});
  const text = (v: unknown): string => (Array.isArray(v) ? v.map(text).filter(Boolean).join(", ") : typeof v === "string" ? v : "");
  const generator = m.claim_generator_info?.[0];
  return {
    status,
    list: status === "trusted" ? list : null,
    signer: m.signature_info?.issuer ?? m.signature_info?.common_name ?? "Unknown signer",
    certificate: m.signature_info?.common_name ?? "",
    algorithm: m.signature_info?.alg ?? "",
    signedAt: m.signature_info?.time ?? null,
    tool: generator?.name ? [generator.name.replace(/_/g, " "), generator.version].filter(Boolean).join(" ") : (m.claim_generator ?? "").split(/[ /]/)[0].replace(/_/g, " "),
    title: m.title ?? "",
    creator: text((work?.author ?? []).map?.((a: any) => a?.name)) || exif.map((e) => text(e["dc:creator"])).find(Boolean) || "",
    actions: [...new Set(actions.map((a) => ACTIONS[a.action]).filter(Boolean))],
    aiGenerated: actions.some((a) => /trainedAlgorithmicMedia$/i.test(a.digitalSourceType ?? "")),
    codes,
  };
}

type Sdk = typeof import("@contentauth/c2pa-web");
let engine: Promise<{ sdk: Sdk; c2pa: any; news: any; c2paList: any }> | null = null;

function start() {
  engine ??= (async () => {
    const [sdk, { default: wasmSrc }] = await Promise.all([import("@contentauth/c2pa-web"), import("@contentauth/c2pa-web/resources/c2pa.wasm?url")]);
    const pem = async (name: string) => {
      const res = await fetch(new URL(`trust/${name}`, document.baseURI));
      if (!res.ok) throw new Error(`Trust list ${name} did not load`);
      return res.text();
    };
    const [anchors, tsa, news] = await Promise.all([pem("c2pa.pem"), pem("c2pa-tsa.pem"), pem("iptc-news-publishers.pem")]);
    // Remote manifests stay off: checking a private image should not tell a third party about it.
    const verify = { verifyTrust: true, remoteManifestFetch: false };
    return {
      sdk,
      c2pa: await sdk.createC2pa({ wasmSrc }),
      news: new sdk.Context({ verify, trust: { allowedList: news }, tsaTrust: { trustAnchors: tsa } }),
      c2paList: new sdk.Context({ verify, trust: { trustAnchors: anchors }, tsaTrust: { trustAnchors: tsa } }),
    };
  })();
  engine.catch(() => (engine = null));
  return engine;
}

/** Returns null when the image carries no embedded credential. */
export async function readCredential(blob: Blob): Promise<Credential | null> {
  if (!mayHaveCredential(new Uint8Array(await blob.arrayBuffer()))) return null;
  const { sdk, c2pa, news, c2paList } = await start();
  const read = async (ctx: any, list: "news" | "c2pa") => {
    const reader = await sdk.Reader.fromBlob(c2pa, blob.type || "image/jpeg", blob, ctx);
    if (!reader) return null;
    try {
      return interpret(await reader.manifestStore(), list);
    } finally {
      await reader.free();
    }
  };
  const first = await read(news, "news");
  if (!first || first.status === "trusted" || first.status === "tampered") return first;
  return (await read(c2paList, "c2pa")) ?? first;
}

export const LIST_NAME = { news: "IPTC Verified News Publishers List", c2pa: "C2PA Trust List" } as const;
