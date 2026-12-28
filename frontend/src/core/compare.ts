// Compares two image files directly: an official image from an archive and the copy someone received.
import { fingerprint } from "./fingerprint";
import { hamming } from "./imaging";
import { Localization, localize } from "./localize";
import { decodeImage } from "./media";
import { MATCH_COSINE, MATCH_HAMMING } from "./pipeline";
import { cosine, embed } from "../ml/embedder";

export interface Comparison {
  verdict: "same" | "changed" | "different";
  similarity: number;
  localization?: Localization;
}

export async function compareImages(official: Blob, copy: Blob): Promise<Comparison> {
  const [a, b] = [await decodeImage(official), await decodeImage(copy)];
  const [fa, fb] = [fingerprint(a), fingerprint(b)];
  const similarity = cosine((await embed(a)).vector, (await embed(b)).vector);
  if (similarity < MATCH_COSINE && hamming(fa.phash, fb.phash) > MATCH_HAMMING) return { verdict: "different", similarity };
  const loc = localize(fa.thumb, fa.color, a.width, a.height, fb.gray, fb.color);
  return { verdict: loc.regions.length && loc.changedFraction > 0.004 ? "changed" : "same", similarity, localization: loc };
}
