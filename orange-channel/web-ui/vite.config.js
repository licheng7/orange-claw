import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "../src/orange_channel/web_ui/static",
    emptyOutDir: true,
    assetsDir: "assets",
    sourcemap: false
  },
  server: {
    host: "127.0.0.1",
    port: 5173
  },
  test: {
    environment: "jsdom",
    setupFiles: "./src/test/setup.js"
  }
});
