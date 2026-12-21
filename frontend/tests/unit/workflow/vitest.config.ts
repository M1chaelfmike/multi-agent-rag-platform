import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  test: { include: ['tests/unit/workflow/*.test.tsx'], environment: 'jsdom' },
});