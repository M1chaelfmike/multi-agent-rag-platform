import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { readFileSync } from 'node:fs';
import { developmentProxy } from './v5Proxy.ts';

export default defineConfig(({ command }) => {
  const env = globalThis.process.env;
  const { CDP_DEV_TLS_CERT: cert, CDP_DEV_TLS_KEY: key } = env;
  return {
    base: '/ui-v2/',
    plugins: [react()],
    server: command === 'serve' ? {
      host: env.CDP_DEV_HOST ?? '127.0.0.1',
      port: Number(env.CDP_DEV_PORT ?? '5173'),
      strictPort: true,
      https: cert && key ? { cert: readFileSync(cert), key: readFileSync(key) } : undefined,
      proxy: developmentProxy(env),
    } : undefined,
    build: { rollupOptions: { output: { manualChunks: {
      framework: ['react', 'react-dom', 'react-dom/client', 'react-router-dom'],
    } } } },
  };
});
