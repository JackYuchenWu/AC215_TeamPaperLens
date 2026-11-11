import type { ApiErrorBody, Badge, HealthResponse, MatchResponse } from './types';

const MOCK = import.meta.env.VITE_MOCK === '1';
const MOCK_DELAY_MS = 1500;

/** Raised for any non-2xx answer. `message` is the sentence the UI shows. */
export class ApiError extends Error {
  status: number;
  detail: Record<string, unknown>;

  constructor(status: number, message: string, detail: Record<string, unknown> = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

export interface MatchOptions {
  topK?: number;
  explain?: boolean;
  signal?: AbortSignal;
}

function fallbackMessage(status: number): string {
  if (status === 504) return 'The model took too long. Please try again.';
  if (status === 503) return 'The matching service is not available right now.';
  if (status === 413) return 'The photos are too large. Try smaller ones.';
  return `Something went wrong (HTTP ${status}).`;
}

async function readError(res: Response): Promise<ApiError> {
  let body: Partial<ApiErrorBody> | null = null;
  try {
    body = (await res.json()) as Partial<ApiErrorBody>;
  } catch {
    body = null;
  }
  const message =
    body && typeof body.error === 'string' && body.error.trim()
      ? body.error
      : fallbackMessage(res.status);
  const detail = body && body.detail && typeof body.detail === 'object' ? body.detail : {};
  return new ApiError(res.status, message, detail);
}

function networkError(err: unknown): Error {
  if (err instanceof DOMException && err.name === 'AbortError') return err;
  return new ApiError(0, "Can't reach the server. Check your connection and try again.");
}

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  if (MOCK) {
    return {
      status: 'ok',
      mode: 'lite',
      stages: { gate: true, read: true, decide: true, explain: false },
    };
  }
  let res: Response;
  try {
    res = await fetch('/health', { signal });
  } catch (err) {
    throw networkError(err);
  }
  if (!res.ok) throw await readError(res);
  return (await res.json()) as HealthResponse;
}

/**
 * "live" only when the backend runs the remote models and every stage is reachable;
 * "warming" while a model is still loading (Cloud Run starts the models on the first visit,
 * and polling /health is what wakes them); "lite" otherwise.
 */
export function badgeFromHealth(health: HealthResponse | null): Badge {
  if (!health || health.mode !== 'remote') return 'lite';
  const s = health.stages;
  if (s.gate && s.read && s.decide) return 'live';
  return health.status === 'starting' ? 'warming' : 'lite';
}

/** Builds the multipart body exactly as the backend expects it. */
export function buildMatchForm(dish: File, menus: File[], opts: MatchOptions = {}): FormData {
  const form = new FormData();
  form.append('dish_image', dish, dish.name);
  for (const menu of menus) form.append('menu_images', menu, menu.name);
  form.append('top_k', String(opts.topK ?? 5));
  // the explanation sentence is off by default: the app shows the top dish only
  form.append('explain', opts.explain === true ? 'true' : 'false');
  return form;
}

export async function matchDish(
  dish: File,
  menus: File[],
  opts: MatchOptions = {},
): Promise<MatchResponse> {
  if (MOCK) {
    await sleep(MOCK_DELAY_MS);
    const sample = await import('./mocks/sample_response.json');
    return sample.default as MatchResponse;
  }
  let res: Response;
  try {
    res = await fetch('/api/match', {
      method: 'POST',
      body: buildMatchForm(dish, menus, opts),
      signal: opts.signal,
    });
  } catch (err) {
    throw networkError(err);
  }
  if (!res.ok) throw await readError(res);
  return (await res.json()) as MatchResponse;
}
