import { test, expect } from "@playwright/test";
test("upload, export, verify and detect changed media", async ({ page }, testInfo) => {
  await page.goto("/");
  await page.getByRole("link", { name: "Analyze media", exact: true }).click();
  await page.getByLabel("Analyst password").fill("synthetic-browser-fixture");
  await page.getByRole("button", { name: "Sign in" }).click();
  const wav = {
    name: "fixture.wav",
    mimeType: "audio/wav",
    buffer: Buffer.concat([Buffer.from("RIFF0000WAVE"), Buffer.alloc(64)]),
  };
  await page.getByLabel("Media file").setInputFiles(wav);
  await page.getByRole("button", { name: "Start analysis" }).click();
  await expect(
    page.getByRole("heading", { name: "fixture.wav" }),
  ).toBeVisible();
  const saved = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download certificate" }).click();
  const download = await saved;
  const cert = testInfo.outputPath(download.suggestedFilename());
  await download.saveAs(cert);
  await page.goto("/#verify");
  await expect(page.getByRole("heading", { name: "Verify a certificate" })).toBeVisible();
  await page.getByLabel("Provenance certificate").setInputFiles(cert);
  await page.getByLabel("Media for integrity check").setInputFiles(wav);
  await page.getByRole("button", { name: "Verify signature" }).click();
  await expect(page.getByRole("status")).toContainText(
    "matches the signed digest",
  );
  await page
    .getByLabel("Media for integrity check")
    .setInputFiles({ ...wav, buffer: Buffer.from("changed") });
  await page.getByRole("button", { name: "Verify signature" }).click();
  await expect(page.getByRole("status")).toContainText(
    "differs from the signed digest",
  );
});

test("mobile review switches frames with the keyboard", async ({page}) => {
  await page.setViewportSize({width:390,height:844});
  const video = {id:"test", name:"video.mp4", media_type:"video/mp4", status:"complete"};
  await page.route("**/api/v1/session", r => r.fulfill({json:{role:"analyst"}}));
  await page.route("**/api/v1/jobs", r => r.fulfill({json:[video]}));
  await page.route("**/api/v1/jobs/test", r => r.fulfill({json:{...video,result:{frames:{leaves:["a","b"]}}}}));
  await page.route("**/api/v1/jobs/test/frames/*/image", r => r.fulfill({contentType:"image/svg+xml",body:'<svg xmlns="http://www.w3.org/2000/svg" width="80" height="80"/>'}));
  await page.goto("/#workbench");
  await page.getByRole("slider",{name:"Frame scrubber"}).press("ArrowRight");
  await expect(page.getByRole("img",{name:"Frame 2 decoded from video.mp4"})).toBeVisible();
  await page.getByRole("button",{name:/Previous frame/}).click();
  await expect(page.getByRole("img",{name:"Frame 1 decoded from video.mp4"})).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test("signed block detects simulated tampering", async ({page}) => {
  await page.goto("/#analysis");
  await page.getByLabel("Analyst password").fill("synthetic-browser-fixture");
  await page.getByRole("button",{name:"Sign in"}).click();
  await page.getByLabel("Media file").setInputFiles({name:"proof.wav",mimeType:"audio/wav",buffer:Buffer.from("RIFF0000WAVE0000")});
  await page.getByRole("button",{name:"Start analysis"}).click();
  await page.getByText("Technical evidence and fingerprints").click();
  await expect(page.getByText("Proof matches the signed root.")).toBeVisible();
  await page.getByRole("button",{name:"Simulate leaf tampering"}).click();
  await expect(page.getByText("Verification failed after simulated tampering.")).toBeVisible();
});
