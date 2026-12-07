import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

// The dev server forwards API calls to the backend so the browser never needs CORS.
// In production nginx does the same (see nginx.conf).
const backend = 'http://localhost:8000';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      '/api': backend,
      '/health': backend,
    },
  },
  build: {
    sourcemap: false,
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/setupTests.ts'],
    include: ['src/**/*.test.{ts,tsx}'],
    // `npm run test:coverage` (CI): text table in the log, HTML + lcov + JSON summary in coverage/
    coverage: {
      provider: 'v8',
      include: ['src/**/*.{ts,tsx}'],
      exclude: [
        'src/__tests__/**',
        'src/main.tsx',
        'src/setupTests.ts',
        'src/vite-env.d.ts',
        'src/types.ts',
        'src/mocks/**',
      ],
      reporter: ['text', 'html', 'lcov', 'json-summary'],
      thresholds: { lines: 70, statements: 70, functions: 70, branches: 60 },
    },
  },
});
