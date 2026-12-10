import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), 'NATEQ_')
  return { plugins: [react()], server: { proxy: {
    '/api': { target: env.NATEQ_BACKEND_PROXY_TARGET || 'http://127.0.0.1:8000', changeOrigin: false },
  } } }
})
