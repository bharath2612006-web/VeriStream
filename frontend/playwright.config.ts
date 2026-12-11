import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "./e2e",
  use: {
    baseURL: "http://127.0.0.1:5173",
    channel: process.env.CHROME_CHANNEL || undefined,
  },
  webServer: [
    {
      command: "python -m uvicorn backend.api:app --port 8000",
      cwd: "..",
      url: "http://127.0.0.1:8000/api/v1/health",
      env: {
        ANALYST_PASSWORD: "synthetic-browser-fixture",
        STATE_DIR: process.env.TEST_STATE_DIR || "data/browser-tests",
      },
    },
    {
      command: "npm run dev -- --host 127.0.0.1 --strictPort",
      url: "http://127.0.0.1:5173",
    },
  ],
});
