import { describe, expect, it, vi } from "vitest";
// @ts-expect-error plain JavaScript Worker without type declarations
import { relay } from "../../worker/index.js";

const ask = (url: string, res = new Response("x", { headers: { "content-type": "image/jpeg" } })) => {
  const fetcher = vi.fn(async () => res);
  return { fetcher, out: relay(new Request(`https://app.test/media?url=${encodeURIComponent(url)}`), fetcher) as Promise<Response> };
};

describe("NASA photo relay", () => {
  it("relays a NASA image", async () => {
    const { out } = ask("https://images-assets.nasa.gov/image/x/x~large.jpg");
    expect((await out).status).toBe(200);
  });
  it.each(["https://evil.test/a.jpg", "http://images-assets.nasa.gov/image/x.jpg", "https://images-assets.nasa.gov.evil.test/image/x.jpg", "https://images-assets.nasa.gov@evil.test/image/x.jpg", "https://images-assets.nasa.gov/image/../secret.txt", "nonsense"])(
    "refuses %s without fetching it",
    async (url) => {
      const { out, fetcher } = ask(url);
      expect([400, 403]).toContain((await out).status);
      expect(fetcher).not.toHaveBeenCalled();
    },
  );
  it("refuses redirects and non-images", async () => {
    expect((await ask("https://images-assets.nasa.gov/image/x.jpg", new Response(null, { status: 302, headers: { location: "https://evil.test" } })).out).status).toBe(502);
    expect((await ask("https://images-assets.nasa.gov/image/x.jpg", new Response("<html>", { headers: { "content-type": "text/html" } })).out).status).toBe(502);
  });
});
