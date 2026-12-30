import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The dev server forwards API calls to FastAPI, so the browser sees one origin
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": "http://localhost:8000" } },
  build: { chunkSizeWarningLimit: 900 },
  test: { environment: "jsdom", include: ["src/**/*.test.tsx"] },
});
