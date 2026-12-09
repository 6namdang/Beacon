import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import path from 'node:path'

const root = import.meta.dirname

// The built bundle is served by FastAPI from src/beacon/server/static, so `npm run
// build` writes straight into the Python package. In development Vite proxies /api
// to the backend, which keeps the frontend origin-agnostic.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { '@': path.resolve(root, 'src') } },
  build: {
    outDir: path.resolve(root, '../src/beacon/server/static'),
    emptyOutDir: true,
    chunkSizeWarningLimit: 1500,
  },
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: process.env.BEACON_API ?? 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
})
