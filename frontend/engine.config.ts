import { defineConfig } from "@playwright/test";
export default defineConfig({
  testMatch: "engine.spec.ts",
  use: { channel: "chrome" },
});
