import { describe, expect, it } from "vitest";
import { parseArtic, parseLoc, parseNasa } from "../src/core/archives";
import { interpret, mayHaveCredential } from "../src/core/c2pa";
import { credentialOutcome, outcome } from "../src/core/outcome";

const store = (state: string, codes: string[], extra: object = {}, ingredient: string[] = []) =>
  ({
    active_manifest: "a",
    validation_state: state,
    validation_status: [...codes, ...ingredient].map((code) => ({ code })),
    validation_results: { activeManifest: { failure: codes.map((code) => ({ code })) } },
    manifests: { a: { signature_info: { issuer: "CBC/Radio-Canada", common_name: "Lens", alg: "Es256", time: "2024-11-06T19:34:27+00:00" }, assertions: [], ...extra } },
  }) as any;

describe("C2PA interpretation", () => {
  it("names the trust list only when the signer is on it", () => {
    expect(interpret(store("Trusted", []), "news")).toMatchObject({ status: "trusted", list: "news", signer: "CBC/Radio-Canada" });
    expect(interpret(store("Valid", ["signingCredential.untrusted"]), "news")).toMatchObject({ status: "unlisted", list: null });
  });
  it("separates an expired certificate from a changed file", () => {
    expect(interpret(store("Invalid", ["signingCredential.untrusted", "signingCredential.expired"]), "news")?.status).toBe("expired");
    expect(interpret(store("Invalid", ["signingCredential.untrusted", "assertion.dataHash.mismatch"]), "news")?.status).toBe("tampered");
    expect(interpret(store("Invalid", ["claimSignature.mismatch"]), "news")?.status).toBe("tampered");
  });
  it("ignores failures that belong to older ingredients", () => {
    expect(interpret(store("Trusted", [], {}, ["claimSignature.mismatch"]), "news")?.status).toBe("trusted");
  });
  it("reports AI generation declared by the signer", () => {
    const extra = { assertions: [{ label: "c2pa.actions.v2", data: { actions: [{ action: "c2pa.created", digitalSourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia" }] } }] };
    const c = interpret(store("Trusted", [], extra), "c2pa")!;
    expect(c.aiGenerated).toBe(true);
    expect(credentialOutcome(c).summary).toContain("generated with AI");
  });
  it("finds the manifest marker only when present", () => {
    expect(mayHaveCredential(new TextEncoder().encode("xxcc2pa.sig"))).toBe(true);
    expect(mayHaveCredential(new TextEncoder().encode("ccc2p"))).toBe(false);
  });
});

describe("plain-language outcome", () => {
  const unlisted = interpret(store("Valid", ["signingCredential.untrusted"]), "news")!;
  it("never calls an unconfirmed signer verified", () => {
    expect(credentialOutcome(unlisted).tone).toBe("warn");
  });
  it("uses the embedded signature only when the log has no match", () => {
    expect(outcome({ verdict: "unknown" }, unlisted).tone).toBe("warn");
    expect(outcome({ verdict: "unknown" }, null).tone).toBe("none");
    expect(outcome({ verdict: "modified" }, interpret(store("Trusted", []), "news")).tone).toBe("bad");
  });
});

describe("archive responses", () => {
  it("reads NASA results and picks a mid-size rendition", () => {
    const link = (size: string, rel: string, width: number) => ({ href: `https://images-assets.nasa.gov/image/x/x~${size}.jpg`, rel, render: "image", width });
    const [r] = parseNasa({ collection: { items: [{ data: [{ nasa_id: "x", title: "Launch", date_created: "1969-07-11T00:00:00Z" }], links: [link("large", "alternate", 1463), link("thumb", "preview", 487), link("orig", "canonical", 2341)] }] } });
    expect(r).toMatchObject({ title: "Launch", date: "1969-07-11", thumb: expect.stringContaining("~thumb"), full: expect.stringContaining("~large"), credit: "NASA" });
  });
  it("reads Library of Congress results and skips preview-only records", () => {
    const item = (id: string, urls: string[]) => ({ id, title: "Migrant mother", date: "1936-01-01", contributor: ["lange, dorothea"], image_url: urls });
    const rs = parseLoc({ results: [item("http://www.loc.gov/item/1/", ["https://tile.loc.gov/a_150px.jpg#h=1", "https://tile.loc.gov/ar.jpg#h=2", "https://tile.loc.gov/av.jpg#h=3"]), item("http://www.loc.gov/item/2/", ["https://tile.loc.gov/b_150px.jpg#h=1"])] });
    expect(rs).toHaveLength(1);
    expect(rs[0]).toMatchObject({ credit: "Dorothea Lange", date: "1936", thumb: "https://tile.loc.gov/ar.jpg", full: "https://tile.loc.gov/av.jpg", page: "https://www.loc.gov/item/1/" });
  });
  it("keeps only public-domain artworks and drops non-https links", () => {
    expect(parseArtic({ data: [{ id: 1, title: "A", image_id: "i", is_public_domain: true }, { id: 2, title: "B", image_id: "j", is_public_domain: false }] })).toHaveLength(1);
    expect(parseNasa({ collection: { items: [{ data: [{ nasa_id: "x" }], links: [{ href: "javascript:alert(1)", rel: "preview" }] }] } })).toHaveLength(0);
  });
});
