import { describe, expect, it } from "vitest";
import { fingerprint } from "../src/core/fingerprint";
import { localize } from "../src/core/localize";
import { hamming } from "../src/core/imaging";
import { sample } from "./helpers";

const cases: [string, string, boolean][] = [
  ["astronaut", "astronaut-edited", true],
  ["rocket", "rocket-edited", true],
  ["coffee", "coffee-edited", true],
  ["coffee", "coffee-shared", false],
  ["cat", "cat-cropped", false],
  ["astronaut", "astronaut", false],
];

describe("tamper localization", () => {
  for (const [o, c, tampered] of cases)
    it(`${c} vs ${o}`, () => {
      const fo = fingerprint(sample(o));
      const fc = fingerprint(sample(c));
      const loc = localize(fo.thumb, fo.color, fo.width, fo.height, fc.gray, fc.color);
      console.log(c, "ham", hamming(fo.phash, fc.phash), "ncc", loc.alignment.ncc.toFixed(3), "box", JSON.stringify(loc.alignment.box), "frac", loc.changedFraction.toFixed(3), "regions", loc.regions.length, loc.regions[0] && JSON.stringify(loc.regions[0]), "gain", loc.gain.toFixed(2), "color", loc.colorShift.toFixed(1));
      expect(loc.changedFraction > 0.01).toBe(tampered);
    });
});
