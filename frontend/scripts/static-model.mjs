// For static hosts that only serve text: rewrite dist/model so weight shards are base64 text files.
import { readFileSync, writeFileSync, unlinkSync } from "node:fs";
const dir = new URL("../dist/model/", import.meta.url);
const manifest = JSON.parse(readFileSync(new URL("model.json", dir)));
for (const g of manifest.weightsManifest) {
  g.paths = g.paths.map((p) => {
    if (p.endsWith(".txt")) return p;
    const out = p.replace(/\.bin$/, "") + ".b64.txt";
    writeFileSync(new URL(out, dir), readFileSync(new URL(p, dir)).toString("base64"));
    unlinkSync(new URL(p, dir));
    return out;
  });
}
writeFileSync(new URL("model.json", dir), JSON.stringify(manifest));
console.log("weights rewritten as base64 text:", manifest.weightsManifest.flatMap((g) => g.paths).join(", "));
