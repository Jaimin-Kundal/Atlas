/// <reference types="vitest/config" />
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The browser only ever talks to one origin: /api/* is forwarded to FastAPI (no CORS needed).
// In Compose and production, Caddy does the same forwarding (infra/Caddyfile).
const API_TARGET = "http://127.0.0.1:8000"; // the Compose api service, published on localhost

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      "/api": { target: API_TARGET, rewrite: (path) => path.replace(/^\/api/, "") },
    },
  },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    restoreMocks: true,
  },
});
