import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, badgeFromHealth, buildMatchForm, fetchHealth, matchDish } from '../api';
import sample from '../mocks/sample_response.json';
import type { HealthResponse } from '../types';

const png = (name: string) =>
  new File([new Uint8Array([137, 80, 78, 71])], name, { type: 'image/png' });

function fakeResponse(status: number, body: unknown): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
  } as unknown as Response;
}

type Call = { url: string; init: RequestInit };

/** Stubs global fetch; every call is recorded so the test can inspect the form. */
function stubFetch(reply: (url: string) => Response | Promise<Response>): Call[] {
  const calls: Call[] = [];
  vi.stubGlobal('fetch', (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    calls.push({ url, init: init ?? {} });
    return Promise.resolve(reply(url));
  });
  return calls;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('matchDish', () => {
  it('posts multipart with one dish_image and a repeated menu_images field', async () => {
    const calls = stubFetch(() => fakeResponse(200, sample));
    const dish = png('dish.jpg');
    const menus = [png('menu-1.jpg'), png('menu-2.jpg'), png('menu-3.jpg')];

    const res = await matchDish(dish, menus, { topK: 3, explain: true });

    expect(res.decision.winner_id).toBe('m0-01');
    expect(res.ranking).toHaveLength(3);
    expect(calls).toHaveLength(1);
    expect(calls[0].url).toBe('/api/match');
    expect(calls[0].init.method).toBe('POST');

    const form = calls[0].init.body;
    expect(form).toBeInstanceOf(FormData);
    const fd = form as FormData;
    expect(fd.getAll('dish_image')).toHaveLength(1);
    expect((fd.get('dish_image') as File).name).toBe('dish.jpg');
    expect(fd.getAll('menu_images').map((f) => (f as File).name)).toEqual([
      'menu-1.jpg',
      'menu-2.jpg',
      'menu-3.jpg',
    ]);
    expect(fd.get('top_k')).toBe('3');
    expect(fd.get('explain')).toBe('true');
    // no Content-Type override: the browser must add the multipart boundary itself
    expect(calls[0].init.headers).toBeUndefined();
  });

  it('maps the error body to the error line', async () => {
    stubFetch(() =>
      fakeResponse(422, {
        error: "The second photo doesn't look like a menu",
        detail: { image: 1, p_menu: 0.12 },
      }),
    );

    const err = await matchDish(png('d.jpg'), [png('m.jpg')]).catch((e: unknown) => e);

    expect(err).toBeInstanceOf(ApiError);
    const apiErr = err as ApiError;
    expect(apiErr.message).toBe("The second photo doesn't look like a menu");
    expect(apiErr.status).toBe(422);
    expect(apiErr.detail).toEqual({ image: 1, p_menu: 0.12 });
  });

  it('falls back to a plain sentence when the body has no error field', async () => {
    stubFetch(() => fakeResponse(504, 'Gateway Timeout'));
    const err = (await matchDish(png('d.jpg'), [png('m.jpg')]).catch(
      (e: unknown) => e,
    )) as ApiError;
    expect(err.status).toBe(504);
    expect(err.message).toBe('The model took too long. Please try again.');
  });

  it('turns a network failure into a readable message', async () => {
    vi.stubGlobal('fetch', () => Promise.reject(new TypeError('Failed to fetch')));
    const err = (await matchDish(png('d.jpg'), [png('m.jpg')]).catch(
      (e: unknown) => e,
    )) as ApiError;
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(0);
    expect(err.message).toMatch(/reach the server/);
  });
});

describe('buildMatchForm', () => {
  it('uses the contract defaults (no explanation)', () => {
    const fd = buildMatchForm(png('d.jpg'), [png('m.jpg')]);
    expect(fd.get('top_k')).toBe('5');
    expect(fd.get('explain')).toBe('false');
    expect(fd.getAll('menu_images')).toHaveLength(1);
  });

  it('sends explain=true only when asked', () => {
    const fd = buildMatchForm(png('d.jpg'), [png('m.jpg')], { explain: true });
    expect(fd.get('explain')).toBe('true');
  });
});

describe('health', () => {
  const allUp: HealthResponse = {
    status: 'ok',
    mode: 'remote',
    stages: { gate: true, read: true, decide: true, explain: true },
  };

  it('fetches /health', async () => {
    const calls = stubFetch(() => fakeResponse(200, allUp));
    const h = await fetchHealth();
    expect(calls[0].url).toBe('/health');
    expect(h.mode).toBe('remote');
  });

  it('shows "live" only when remote and the gate, read and decide stages are up', () => {
    expect(badgeFromHealth(allUp)).toBe('live');
    expect(badgeFromHealth({ ...allUp, stages: { ...allUp.stages, explain: false } })).toBe('live');
    expect(badgeFromHealth({ ...allUp, stages: { ...allUp.stages, decide: false } })).toBe('lite');
    expect(badgeFromHealth({ ...allUp, mode: 'lite' })).toBe('lite');
    expect(badgeFromHealth(null)).toBe('lite');
  });
});
