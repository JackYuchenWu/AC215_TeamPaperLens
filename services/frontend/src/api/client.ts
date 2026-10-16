import type { ApiErrorBody, HealthResponse, PaperResponse, SearchResponse } from './types';
import { ApiError } from './errors';
import * as mock from './mock';

export { ApiError };

export const USE_MOCK = import.meta.env.VITE_USE_MOCK === 'true';
export const API_BASE = (import.meta.env.VITE_API_BASE ?? 'http://localhost:8000').replace(/\/$/, '');

/** Relative URLs in responses resolve against the API origin. */
export function apiUrl(path: string): string {
  return /^https?:\/\//.test(path) ? path : `${API_BASE}${path}`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(apiUrl(path), init);
  } catch {
    throw new ApiError(0, 'network_error', `Can't reach the PaperLens API at ${API_BASE}.`, true);
  }
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const err = (body as ApiErrorBody | null)?.error;
    throw new ApiError(
      res.status,
      err?.code ?? 'internal_error',
      err?.message ?? `Request failed (${res.status}).`,
      err?.retryable ?? res.status >= 500,
    );
  }
  return body as T;
}

export type Health =
  | { state: 'ready'; data: HealthResponse }
  | { state: 'preparing'; data: HealthResponse | null }
  | { state: 'offline' };

/** GET /health. 503 carries the same body with status "not_ready". */
export async function getHealth(): Promise<Health> {
  if (USE_MOCK) return mock.health();
  try {
    const res = await fetch(apiUrl('/health'));
    const data = (await res.json().catch(() => null)) as HealthResponse | null;
    if (res.ok && data?.status === 'ready') return { state: 'ready', data };
    return { state: 'preparing', data };
  } catch {
    return { state: 'offline' };
  }
}

export function createSearch(query: string, pageSize = 20): Promise<SearchResponse> {
  if (USE_MOCK) return mock.createSearch(query, pageSize);
  return request('/api/v1/searches', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, page_size: pageSize }),
  });
}

export function getNextPage(searchId: string, cursor: string): Promise<SearchResponse> {
  if (USE_MOCK) return mock.nextPage(searchId, cursor);
  return request(
    `/api/v1/searches/${encodeURIComponent(searchId)}/results?cursor=${encodeURIComponent(cursor)}`,
  );
}

export function getPaper(paperId: string): Promise<PaperResponse> {
  if (USE_MOCK) return mock.paper(paperId);
  return request(`/api/v1/papers/${encodeURIComponent(paperId)}`);
}

/**
 * Download PDF. Fetches the bytes so 409/502/504 can be shown as a message
 * instead of a broken browser tab, then saves them with the server's filename.
 */
export async function downloadPdf(downloadUrl: string, fallbackName: string): Promise<void> {
  if (USE_MOCK) return mock.download(downloadUrl);
  let res: Response;
  try {
    res = await fetch(apiUrl(downloadUrl));
  } catch {
    throw new ApiError(0, 'network_error', `Can't reach the PaperLens API at ${API_BASE}.`, true);
  }
  if (!res.ok) {
    const body = (await res.json().catch(() => null)) as ApiErrorBody | null;
    throw new ApiError(
      res.status,
      body?.error.code ?? 'pdf_upstream_error',
      body?.error.message ?? 'The PDF could not be downloaded.',
      body?.error.retryable ?? true,
    );
  }
  const blob = await res.blob();
  const disposition = res.headers.get('Content-Disposition') ?? '';
  const name = /filename="?([^";]+)"?/i.exec(disposition)?.[1] ?? fallbackName;
  const href = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = href;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(href), 10_000);
}
