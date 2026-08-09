import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// The frontend talks to the FastAPI backend on http://localhost:8000.
// REST calls go through the /api proxy below; the WebSocket stream connects
// directly to ws://<host>:8000 (see src/api.js).
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    host: true,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
      '/ws': {
        target: 'ws://localhost:8000',
        ws: true,
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
  },
});
