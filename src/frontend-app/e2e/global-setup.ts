import type { FullConfig } from '@playwright/test';

/** Waits until the app answers and reports every model stage as ready. */
export default async function globalSetup(config: FullConfig): Promise<void> {
  const baseURL = config.projects[0]?.use.baseURL ?? 'http://localhost:3000';
  const deadline = Date.now() + 90_000;
  let last = 'no answer';
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${baseURL}/health`);
      if (res.ok) {
        const body = (await res.json()) as { status?: string };
        if (body.status === 'ok') return;
        last = `health status "${body.status}"`;
      } else {
        last = `HTTP ${res.status}`;
      }
    } catch (err) {
      last = err instanceof Error ? err.message : String(err);
    }
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
  throw new Error(
    `The app at ${baseURL} is not ready (${last}). Start it with fake models first: ` +
      'docker compose -f docker-compose.yml -f docker-compose.e2e.yml up -d --build',
  );
}
