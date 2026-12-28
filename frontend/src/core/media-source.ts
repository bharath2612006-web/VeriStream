// Fetches the bytes of a library image so its pixels can be analysed.
// NASA's image CDN often leaves out the cross-origin header browsers require, so its photos come
// through this app's own /media relay (worker/index.js on Cloudflare, backend/app/main.py locally).
export async function fetchImage(url: string, signal?: AbortSignal): Promise<Blob> {
  const relayed = new URL(url).host === "images-assets.nasa.gov";
  // The page may already have shown this image without CORS, and that cached copy would be refused here.
  const res = await fetch(relayed ? `/media?url=${encodeURIComponent(url)}` : url, { signal, cache: relayed ? "default" : "no-store" });
  if (!res.ok) throw new Error(`The source answered ${res.status}`);
  const blob = await res.blob();
  if (!blob.type.startsWith("image/")) throw new Error("The source did not return an image");
  return blob;
}
