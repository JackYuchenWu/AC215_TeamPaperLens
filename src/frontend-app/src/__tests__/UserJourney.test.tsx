/**
 * End-to-end user journey through the whole UI, with the backend replaced by a stubbed fetch
 * that answers like the real API (same JSON bodies and status codes as api-service).
 *
 * open the app -> the badge reads "live" -> pick a dish and a menu -> press the button
 * -> the button shows progress -> the API rejects the menu (422) -> one error line
 * -> swap the menu photo -> press again -> the result card -> start over with new photos.
 */
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import App from '../App';
import { highConfidence } from './fixtures';

const png = (name: string) =>
  new File([new Uint8Array([137, 80, 78, 71])], name, { type: 'image/png' });

const json = (status: number, body: unknown) =>
  ({ ok: status >= 200 && status < 300, status, json: async () => body }) as unknown as Response;

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('user journey', () => {
  it('recovers from a rejected menu photo and then shows the match', async () => {
    const answers = [
      json(422, { error: "The menu photo doesn't look like a menu", detail: {} }),
      json(200, highConfidence),
    ];
    const posts: FormData[] = [];
    let release: () => void = () => {};
    vi.stubGlobal('fetch', (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).endsWith('/health')) {
        return Promise.resolve(
          json(200, {
            status: 'ok',
            mode: 'remote',
            stages: { gate: true, read: true, decide: true, explain: true },
          }),
        );
      }
      posts.push(init?.body as FormData);
      const answer = answers.shift()!;
      // hold the first answer until the test has seen the busy state
      return posts.length === 1
        ? new Promise<Response>((resolve) => (release = () => resolve(answer)))
        : Promise.resolve(answer);
    });

    render(<App />);
    expect(await screen.findByText('live')).toBeTruthy();

    // pick photos and press the button
    fireEvent.change(screen.getByLabelText('Dish photo', { selector: 'input' }), {
      target: { files: [png('dish.png')] },
    });
    fireEvent.change(screen.getByLabelText('Menu photos', { selector: 'input' }), {
      target: { files: [png('receipt.png')] },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Find my dish' }));

    // while waiting: the button is busy and the page is in the working state
    await waitFor(() => expect(document.querySelector('button[aria-busy="true"]')).toBeTruthy());
    release();

    // the API's 422 becomes one readable line
    expect((await screen.findByRole('alert')).textContent).toBe(
      "The menu photo doesn't look like a menu",
    );

    // the user swaps the menu photo and tries again
    fireEvent.click(screen.getByRole('button', { name: 'Remove menu photo 1' }));
    fireEvent.change(screen.getByLabelText('Menu photos', { selector: 'input' }), {
      target: { files: [png('menu.png')] },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Find my dish' }));

    expect(await screen.findByRole('heading', { name: 'Pad Thai with fresh shrimp' })).toBeTruthy();
    await waitFor(() =>
      expect(screen.getByRole('main').getAttribute('data-status')).toBe('result'),
    );
    expect(screen.queryByRole('alert')).toBeNull();

    // the second request carried the new menu photo
    expect(posts).toHaveLength(2);
    const menus = posts[1].getAll('menu_images') as File[];
    expect(menus.map((f) => f.name)).toEqual(['menu.png']);
    expect((posts[1].get('dish_image') as File).name).toBe('dish.png');

    // starting over: removing the dish photo clears the result and disables the button
    fireEvent.click(screen.getByRole('button', { name: 'Remove dish photo' }));
    expect(
      (screen.getByRole('button', { name: 'Find my dish' }) as HTMLButtonElement).disabled,
    ).toBe(true);
  });
});
