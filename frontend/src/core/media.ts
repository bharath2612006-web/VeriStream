// Browser-only helpers: decode files to pixels and make small JPEG previews.
import type { Raster } from "./imaging";

const MAX_SIDE = 3000;

export async function decodeImage(blob: Blob): Promise<Raster> {
  const bmp = await createImageBitmap(blob, { imageOrientation: "from-image" } as ImageBitmapOptions);
  const s = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  const w = Math.max(1, Math.round(bmp.width * s));
  const h = Math.max(1, Math.round(bmp.height * s));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(bmp, 0, 0, w, h);
  bmp.close();
  const data = ctx.getImageData(0, 0, w, h).data;
  return { width: w, height: h, data };
}

export function rasterToCanvas(r: Raster): HTMLCanvasElement {
  const c = document.createElement("canvas");
  c.width = r.width;
  c.height = r.height;
  c.getContext("2d")!.putImageData(new ImageData(new Uint8ClampedArray(r.data), r.width, r.height), 0, 0);
  return c;
}

export async function canvasToBytes(c: HTMLCanvasElement, type = "image/jpeg", quality = 0.82): Promise<Uint8Array> {
  const blob: Blob = await new Promise((res, rej) => c.toBlob((b) => (b ? res(b) : rej(new Error("encode failed"))), type, quality));
  return new Uint8Array(await blob.arrayBuffer());
}

/** Small display copy kept in the log so verifiers can see the signed original side by side. */
export async function makePreview(r: Raster, max = 360): Promise<Uint8Array> {
  const src = rasterToCanvas(r);
  const s = Math.min(1, max / Math.max(r.width, r.height));
  const c = document.createElement("canvas");
  c.width = Math.round(r.width * s);
  c.height = Math.round(r.height * s);
  const ctx = c.getContext("2d")!;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(src, 0, 0, c.width, c.height);
  return canvasToBytes(c, "image/jpeg", 0.8);
}

export function grayToDataUrl(g: Uint8Array, w: number, h: number): string {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const img = new ImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = g[i];
    img.data[i * 4 + 3] = 255;
  }
  c.getContext("2d")!.putImageData(img, 0, 0);
  return c.toDataURL();
}

export const jpegDataUrl = (b64: string) => "data:image/jpeg;base64," + b64;
