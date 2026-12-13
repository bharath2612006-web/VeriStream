import { test, expect } from "@playwright/test";

test("review an existing video and open its signed record", async ({page}) => {
  test.setTimeout(90000);
  await page.goto("http://localhost:8080/#engine");
  const select = page.locator("select").first();
  await expect(select).toBeVisible();
  const id = await select.inputValue();
  expect(id).toBeTruthy();
  const pictures = page.locator(".sample-grid img");
  await expect(pictures).toHaveCount(4, {timeout: 70000});
  await expect.poll(() => pictures.evaluateAll(items => items.every(img => (img as HTMLImageElement).naturalWidth === 320))).toBe(true);
  await page.getByText("Open signed report").click();
  await expect(page).toHaveURL(new RegExp("#provenance/" + id + "$"));
  await expect(page.getByText("Digital signature report")).toBeVisible();
});
