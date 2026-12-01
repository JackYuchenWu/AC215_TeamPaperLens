import { defineConfig, devices } from '@playwright/test';

// Browser end-to-end tests. They drive a real browser against the running app: the frontend
// container and the API container, with the API on fake models (docker-compose.e2e.yml).
// `make test-e2e` starts the app, runs these tests and stops the app again.
const baseURL = process.env.E2E_BASE_URL ?? 'http://localhost:3000';

export default defineConfig({
  testDir: './e2e',
  globalSetup: './e2e/global-setup.ts',
  // one browser at a time: the tests share one API and its menu cache
  fullyParallel: false,
  workers: 1,
  timeout: 30_000,
  reporter: [
    ['list'],
    ['html', { open: 'never' }],
    ['junit', { outputFile: 'test-results-e2e.xml' }],
  ],
  use: {
    baseURL,
    screenshot: 'only-on-failure',
    trace: 'retain-on-failure',
  },
  projects: [
    {
      name: 'chromium',
      // PW_CHANNEL=chrome uses the installed Google Chrome instead of Playwright's own Chromium
      use: { ...devices['Desktop Chrome'], channel: process.env.PW_CHANNEL || undefined },
    },
  ],
});
