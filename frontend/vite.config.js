import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// base './' so the built dashboard works from any path. In `npm run dev`, /api is proxied to the backend
// (start it with launchers/serve.sh); set VITE_API to point elsewhere.
export default defineConfig({
  base: './',
  plugins: [react()],
  server: { proxy: { '/api': process.env.VITE_API || 'http://127.0.0.1:8000' } },
});
