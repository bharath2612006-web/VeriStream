// Regenerates public/seed.json by running the real publishing pipeline in Chromium.
// Usage: npx vite --port 5179 & node scripts/make-seed.mjs
import { chromium } from "playwright";
import { writeFileSync } from "node:fs";

const browser = await chromium.launch({ args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
const page = await browser.newPage();
page.on("console", (m) => console.log("[page]", m.text()));
await page.goto("http://127.0.0.1:5179/seed.html");
await page.waitForFunction(() => document.getElementById("out")?.textContent?.startsWith("done") || document.getElementById("out")?.textContent?.startsWith("error"), null, { timeout: 180000 });
const status = await page.textContent("#out");
if (!status.startsWith("done")) throw new Error(status);
const seed = await page.evaluate(() => window.__seed);
writeFileSync(new URL("../public/seed.json", import.meta.url), seed);
console.log(status, "→ public/seed.json", seed.length, "bytes");
await browser.close();
