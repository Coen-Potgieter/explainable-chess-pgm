import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base "./": the site works from any path (GitHub Pages serves it under /<repo>/).
export default defineConfig({
  base: "./",
  plugins: [react()],
  worker: { format: "es" },
});
