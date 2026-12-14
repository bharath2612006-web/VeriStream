import {test, expect} from "@playwright/test";

test("local demo shows experimental score and clears it on failure", async ({page}) => {
  await page.route("**/api/v1/jobs**", route => {
    const path = new URL(route.request().url()).pathname;
    const job = {id:"sample", name:"sample.mp4", media_type:"video/mp4", created:1, status:"complete"};
    if (path.endsWith("/media")) return route.fulfill({body:"clip"});
    if (path.endsWith("/samples")) return route.fulfill({json:{frames:[], audio:false}});
    return route.fulfill({json:path.endsWith("/jobs") ? [job] : {...job,
      certificate:{manifest:{size:4,media_type:job.media_type}}, result:{source:"demo"}}});
  });
  let failed = false;
  await page.route("**/local-preview", route => route.fulfill({json:failed ?
    {status:"failed",error:{code:"video_unreadable"}} :
    {status:"completed",is_mock:false,video_fake_score:0.51,audio_status:"no_track"}}));
  await page.goto("/#engine");
  await expect(page.getByRole("heading", {name:/Experimental classification Deepfake/i})).toBeVisible();
  await expect(page.locator(".ml-metrics")).toContainText("0.5100");
  await expect(page.locator(".ml-metrics")).toContainText("No track");
  await page.setViewportSize({width:375,height:812});
  expect(await page.locator(".ml-output").evaluate(el => el.scrollWidth <= el.clientWidth && el.getBoundingClientRect().right <= innerWidth)).toBe(true);
  failed = true;
  await page.reload();
  await expect(page.getByText(/video_unreadable/)).toBeVisible();
  await expect(page.getByText(/Experimental classification/)).toHaveCount(0);
});
