// Turns the technical results into the plain answers shown at the top of a report.
import type { Credential } from "./c2pa";
import { LIST_NAME } from "./c2pa";
import type { VerifyResult } from "./pipeline";

export interface Outcome {
  tone: "ok" | "warn" | "bad" | "none";
  headline: string;
  summary: string;
  who: string;
  whoDetail: string;
  changed: string;
  changedDetail: string;
  rely: string;
  relyDetail: string;
}

type Subset = Pick<VerifyResult, "verdict" | "localization" | "record">;

/** What an embedded C2PA credential says by itself. */
export function credentialOutcome(c: Credential): Outcome {
  const ai = c.aiGenerated ? " The signer states that it was generated with AI." : "";
  if (c.status === "tampered") {
    const edited = c.codes.includes("assertion.dataHash.mismatch");
    return {
      tone: "bad",
      headline: edited ? "This file was changed after it was signed" : "The signature in this file is not valid",
      summary: `It carries a signature from ${c.signer}, but ${edited ? "the image data is different from what was signed" : "the signature did not pass its checks"}. Look for the original.`,
      who: "Not confirmed",
      whoDetail: `The failed signature names ${c.signer}.`,
      changed: edited ? "Yes, since it was signed" : "Can't tell",
      changedDetail: edited ? "The signature cannot show which part changed." : "Without a valid signature there is nothing to compare with.",
      rely: "No",
      relyDetail: "A signature that fails its check proves nothing about where the image came from.",
    };
  }
  const intact = { changed: "Not since it was signed", changedDetail: "Every byte covered by the signature is intact." };
  if (c.status === "trusted")
    return {
      tone: "ok",
      headline: `Signed by ${c.signer}`,
      summary: `This is the exact file ${c.signer} signed, and their certificate is on a recognised trust list.${ai}`,
      who: c.signer,
      whoDetail: `Certificate found on the ${LIST_NAME[c.list ?? "c2pa"]}.`,
      ...intact,
      rely: "Yes, for who signed it",
      relyDetail: "A signature proves the source and that the file is intact. It does not prove that the caption or the scene is true.",
    };
  return {
    tone: "warn",
    headline: "Signed, but the signer is not confirmed",
    summary: `The file is unchanged since it was signed in the name of ${c.signer}. ${c.status === "expired" ? "The certificate has expired" : "That certificate is not on the trust lists VeriStream checks"}, so the name cannot be confirmed.${ai}`,
    who: `Claims to be ${c.signer}`,
    whoDetail: c.status === "expired" ? "The signing certificate has expired." : "The certificate is not on a trust list we check.",
    ...intact,
    rely: "Only partly",
    relyDetail: "The file is intact, but confirm the source another way.",
  };
}

export function outcome(r: Subset, cred: Credential | null): Outcome {
  // A match in VeriStream's own log says more than the embedded signature, because it can show what changed.
  if (r.verdict === "unknown" && cred) return credentialOutcome(cred);
  const name = r.record?.manifest.publisher.name ?? "the publisher";
  const self = "The publisher chose this name themselves; the signature proves the key, not the name.";
  const sound = { rely: "Yes, for this record", relyDetail: "The signature is valid and the entry is in the public log." };
  switch (r.verdict) {
    case "original":
      return { tone: "ok", headline: "This is the original", summary: `It is the exact file that ${name} published.`, who: name, whoDetail: self, changed: "No", changedDetail: "Every byte is the same.", ...sound };
    case "reencoded":
      return {
        tone: "ok",
        headline: "Genuine, but not the original file",
        summary: `The picture matches what ${name} published. The file was only compressed, resized or cropped, as sharing apps do.`,
        who: name,
        whoDetail: self,
        changed: "Not the picture itself",
        changedDetail: "Only the file was re-saved.",
        ...sound,
      };
    case "modified":
      return {
        tone: "bad",
        headline: "This image has been changed",
        summary: `It started as an image from ${name}, but about ${Math.max(1, Math.round((r.localization?.changedFraction ?? 0) * 100))}% of the picture is different from what they published.`,
        who: name,
        whoDetail: "They published the original, not this version.",
        changed: "Yes",
        changedDetail: "",
        rely: "Not this copy",
        relyDetail: "The original's signature and log entry are valid, so use the published original instead.",
      };
    case "invalid":
      return {
        tone: "bad",
        headline: "The record for this image failed its checks",
        summary: "We found a matching record, but its signature or its place in the log did not check out.",
        who: "Not confirmed",
        whoDetail: `The record names ${name}.`,
        changed: "Can't tell",
        changedDetail: "There is no trustworthy original to compare with.",
        rely: "No",
        relyDetail: "Treat the record as unreliable.",
      };
    default:
      return {
        tone: "none",
        headline: "We can't confirm this image",
        summary: "No publisher has signed it, and nothing in the public log looks like it. That does not mean it is fake.",
        who: "Unknown",
        whoDetail: "The file has no signature and no matching record.",
        changed: "Can't tell",
        changedDetail: "There is no published original to compare with.",
        rely: "Not without another source",
        relyDetail: "Try the image library, or look for the earliest copy online.",
      };
  }
}
