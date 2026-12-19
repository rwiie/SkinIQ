import { fileURLToPath } from 'node:url'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig } from 'vite'
import { viteSingleFile } from 'vite-plugin-singlefile'

// The FastAPI server (api/main.py) runs on :8000; `npm run dev` forwards /api to it.
// `npm run build:demo` makes a static, single-file preview (no server) in dist-demo/, answering from
// sample results precomputed by tools/make_web_demo.py into web/demo/.
export default defineConfig(({ mode }) => {
  const demo = mode === 'demo'
  return {
    base: demo ? './' : '/',
    plugins: [react(), tailwindcss(), ...(demo ? [viteSingleFile()] : [])],
    resolve: {
      alias: { '@demo': fileURLToPath(new URL(demo ? './src/demo/preview.ts' : './src/demo/stub.ts', import.meta.url)) },
    },
    define: { 'import.meta.env.VITE_DEMO': JSON.stringify(demo ? '1' : '0') },
    build: demo ? { outDir: 'dist-demo', assetsInlineLimit: 100_000_000 } : {},
    server: { proxy: { '/api': 'http://127.0.0.1:8000', '/app/static': 'http://127.0.0.1:8000' } },
  }
})
