import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { fileURLToPath } from 'node:url';

// The About and Evaluation pages read their numbers straight from the repo
// (experiments/, data/metadata/, artifacts/*/manifest.json) at build time, so
// `@repo` points at the repository root two levels up.
const repoRoot = fileURLToPath(new URL('../..', import.meta.url));

export default defineConfig({
  plugins: [react()],
  resolve: { alias: { '@repo': repoRoot } },
  server: { port: 5173, fs: { allow: [repoRoot] } },
});
