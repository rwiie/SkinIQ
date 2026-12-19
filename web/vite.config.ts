import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig } from 'vite'

// The FastAPI server (api/main.py) runs on :8000; `npm run dev` forwards /api to it.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { proxy: { '/api': 'http://127.0.0.1:8000', '/app/static': 'http://127.0.0.1:8000' } },
})
