import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import App from '../App';
import sample from '../mocks/sample_response.json';

const png = (name: string) =>
  new File([new Uint8Array([137, 80, 78, 71])], name, { type: 'image/png' });

function fakeResponse(status: number, body: unknown): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
  } as unknown as Response;
}

const healthy = {
  status: 'ok',
  mode: 'remote',
  stages: { gate: true, read: true, decide: true, explain: true },
};

function stubBackend(match: () => Response) {
  vi.stubGlobal('fetch', (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith('/health')) return Promise.resolve(fakeResponse(200, healthy));
    return Promise.resolve(match());
  });
}

function fillPickers() {
  fireEvent.change(screen.getByLabelText('Dish photo', { selector: 'input' }), {
    target: { files: [png('dish.png')] },
  });
  fireEvent.change(screen.getByLabelText('Menu photos', { selector: 'input' }), {
    target: { files: [png('menu-1.png'), png('menu-2.png')] },
  });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('App', () => {
  it('enables the button only once both pickers are filled', async () => {
    stubBackend(() => fakeResponse(200, sample));
    render(<App />);
    expect(await screen.findByText('live')).toBeTruthy();

    const button = screen.getByRole('button', { name: 'Find my dish' }) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    expect(screen.getByRole('main').getAttribute('data-status')).toBe('idle');

    fillPickers();
    expect(button.disabled).toBe(false);
    expect(screen.getByRole('main').getAttribute('data-status')).toBe('ready');
    expect(screen.getByText('2 of 5 photos')).toBeTruthy();
  });

  it('shows the error body as one line under the button', async () => {
    stubBackend(() =>
      fakeResponse(422, { error: "The second photo doesn't look like a menu", detail: {} }),
    );
    render(<App />);
    fillPickers();
    fireEvent.click(screen.getByRole('button', { name: 'Find my dish' }));

    const line = await screen.findByRole('alert');
    expect(line.textContent).toBe("The second photo doesn't look like a menu");
    expect(screen.getByRole('main').getAttribute('data-status')).toBe('error');
    expect(screen.getByRole('button', { name: 'Find my dish' })).toBeTruthy();
    expect(screen.queryByText('Best match')).toBeNull();
  });

  it('renders the result and the menus sheet after a match', async () => {
    stubBackend(() => fakeResponse(200, sample));
    render(<App />);
    fillPickers();
    fireEvent.click(screen.getByRole('button', { name: 'Find my dish' }));

    expect(await screen.findByRole('heading', { name: 'Pad Thai with fresh shrimp' })).toBeTruthy();
    await waitFor(() =>
      expect(screen.getByRole('main').getAttribute('data-status')).toBe('result'),
    );
    expect(screen.getByText('See what we read')).toBeTruthy();
    const winnerRow = document.querySelector('.menu li.is-winner');
    expect(winnerRow?.textContent).toContain('ผัดไทยกุ้งสด');
    expect(screen.queryByRole('alert')).toBeNull();
  });
});
