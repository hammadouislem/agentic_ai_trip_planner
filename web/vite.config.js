import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// In development the React app runs on :5173 and forwards /api to the FastAPI server on :8501.
// In production `npm run build` writes web/dist, which FastAPI serves itself (one port, one tunnel).
export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/api': 'http://localhost:8501' } },
})
