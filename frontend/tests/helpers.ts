import { readFileSync } from "node:fs";
import jpeg from "jpeg-js";
import type { Raster } from "../src/core/imaging";

export function loadJpeg(path: string): Raster {
  const d = jpeg.decode(readFileSync(path), { useTArray: true, formatAsRGBA: true });
  return { width: d.width, height: d.height, data: d.data };
}
export const sample = (n: string) => loadJpeg(new URL(`../public/samples/${n}.jpg`, import.meta.url).pathname);
