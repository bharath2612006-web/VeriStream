// Dev-only page (served by `vite`, not part of the build). Signs the sample originals with a
// throwaway demo publisher key and writes the resulting log records to window.__seed.
// The private key is generated here and discarded; only public records are kept.
import { BrowserLedger } from "../src/core/ledger";
import { createIdentity, forgetIdentity } from "../src/core/identity";
import { publish } from "../src/core/pipeline";
import { loadModel } from "../src/ml/embedder";

const ORIGINALS = [
  ["astronaut.jpg", "Astronaut portrait", "Official crew portrait in a launch and entry suit, with a shuttle model behind.", "NASA (public domain)", "Studio portrait"],
  ["rocket.jpg", "Rocket on the launch pad", "A rocket stands between lightning towers before a night launch.", "SpaceX (public domain)", "Press photo"],
  ["coffee.jpg", "Espresso", "A red espresso cup and saucer on a wooden counter.", "Rachel Michetti (CC0)", "Camera"],
  ["cat.jpg", "Chelsea the cat", "Close portrait of a tabby cat.", "Stéfan van der Walt (CC0)", "Camera"],
  ["hubble.jpg", "Hubble eXtreme Deep Field", "Thousands of galaxies in a small patch of sky.", "NASA (public domain)", "Space telescope"],
];

(async () => {
  localStorage.clear();
  await loadModel();
  const ledger = new BrowserLedger([]);
  const id = createIdentity("VeriStream Demo Desk");
  for (const [file, title, caption, creator, source] of ORIGINALS) {
    const blob = await (await fetch(`/samples/${file}`)).blob();
    await publish(new File([blob], file, { type: "image/jpeg" }), { title, caption, creator, source }, id, ledger, () => {});
  }
  forgetIdentity();
  const records = await ledger.list(0, 100);
  (window as any).__seed = JSON.stringify(records);
  localStorage.clear();
  document.getElementById("out")!.textContent = `done ${records.length}`;
})().catch((e) => {
  document.getElementById("out")!.textContent = "error " + e;
});
