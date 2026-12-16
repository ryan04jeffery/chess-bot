import { resolve } from "node:path";
import { defineConfig } from "vite";

// Multi-threaded WebAssembly needs "cross-origin isolation": these two headers.
// The live server (Caddy) sends the same ones.
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  server: { headers: isolation },
  preview: { headers: isolation },
  worker: { format: "es" },
  build: {
    rollupOptions: {
      input: { main: resolve(import.meta.dirname, "index.html"), bench: resolve(import.meta.dirname, "bench.html") },
    },
  },
});
