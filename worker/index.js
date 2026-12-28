// Relays NASA photos so the browser can compare a copy with them. NASA's image CDN caches responses
// without the cross-origin header, so reading the pixels directly fails for many photos.
// Only this one host is relayed: the endpoint must not become an open proxy.
const ALLOWED = /^https:\/\/images-assets\.nasa\.gov\/image\/[^?#]+\.(?:jpe?g|png)$/i;
const MAX_BYTES = 25 * 1024 * 1024;

export async function relay(request, fetcher = fetch) {
  if (request.method !== "GET") return new Response("Method not allowed", { status: 405 });
  let target;
  try {
    target = new URL(new URL(request.url).searchParams.get("url") ?? "").toString();
  } catch {
    return new Response("Missing or invalid url", { status: 400 });
  }
  if (!ALLOWED.test(target)) return new Response("This source is not allowed", { status: 403 });
  const res = await fetcher(target, { redirect: "manual" });
  const type = res.headers.get("content-type") ?? "";
  if (res.status !== 200 || !/^image\/(jpeg|png)\b/.test(type)) return new Response("The source did not return an image", { status: 502 });
  if (Number(res.headers.get("content-length") ?? 0) > MAX_BYTES) return new Response("Image too large", { status: 413 });
  return new Response(res.body, { headers: { "content-type": type, "cache-control": "public, max-age=86400", "x-content-type-options": "nosniff" } });
}

export default {
  fetch(request, env) {
    return new URL(request.url).pathname === "/media" ? relay(request) : env.ASSETS.fetch(request);
  },
};
