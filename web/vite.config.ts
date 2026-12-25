import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The API service serves the built app in production; in dev, Vite serves
// the app and proxies API calls to the backend on port 8000.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": "http://localhost:8000",
    },
  },
});
