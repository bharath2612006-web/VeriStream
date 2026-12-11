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

test("mobile workbench supports keyboard frame selection", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/#workbench");
  const scrub = page.getByRole("slider", { name: "Frame scrubber" });
  await scrub.focus();
  await scrub.press("ArrowRight");
  await expect(page.getByRole("heading", { name: "Frame 001" })).toBeVisible();
  await page.getByRole("button", { name: "Hide heatmap" }).click();
  await expect(
    page.getByRole("button", { name: "Show heatmap" }),
  ).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
});

test("fixture signature and frame proof respond to tampering", async ({
  page,
}) => {
  await page.goto("/#workbench");
  await page
    .getByText("Frame Merkle tree · Fixture signature verified")
    .click();
  await expect(page.getByText("Proof matches the signed root.")).toBeVisible();
  await page.getByRole("button", { name: "Simulate leaf tampering" }).click();
  await expect(
    page.getByText("Verification failed after simulated tampering."),
  ).toBeVisible();
  await page.getByRole("button", { name: "Restore original leaf" }).click();
  await page.getByRole("button", { name: "003", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Frame 003" })).toBeVisible();
});
