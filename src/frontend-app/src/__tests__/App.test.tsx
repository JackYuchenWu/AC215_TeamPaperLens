import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import App from '../App';
import { abstained, highConfidence } from './fixtures';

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

function stubBackend(match: () => Response, health: unknown = healthy) {
  vi.stubGlobal('fetch', (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith('/health')) return Promise.resolve(fakeResponse(200, health));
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
  it('starts with the placeholder and enables the button only once both pickers are filled', async () => {
    stubBackend(() => fakeResponse(200, highConfidence));
    render(<App />);
    expect(await screen.findByText('live')).toBeTruthy();
    expect(screen.getByText('Your match will appear here')).toBeTruthy();
    expect(screen.getByText('0 of 5')).toBeTruthy();

    const button = screen.getByRole('button', { name: 'Find my dish' }) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    expect(screen.getByRole('main').getAttribute('data-status')).toBe('idle');

    fillPickers();
    expect(button.disabled).toBe(false);
    expect(screen.getByRole('main').getAttribute('data-status')).toBe('ready');
    expect(screen.getByText('2 of 5')).toBeTruthy();
    expect(screen.getByAltText('Your dish photo')).toBeTruthy();
    expect(screen.getAllByAltText(/Menu photo \d/)).toHaveLength(2);
  });

  it('shows "lite" when the backend is not running the remote models', async () => {
    stubBackend(() => fakeResponse(200, highConfidence), {
      ...healthy,
      stages: { ...healthy.stages, decide: false },
    });
    render(<App />);
    expect(await screen.findByText('lite')).toBeTruthy();
  });

  it('clears a picked photo with its remove button', async () => {
    stubBackend(() => fakeResponse(200, highConfidence));
    render(<App />);
    fillPickers();
    fireEvent.click(screen.getByRole('button', { name: 'Remove dish photo' }));
    expect(screen.queryByAltText('Your dish photo')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Remove menu photo 1' }));
    expect(screen.getByText('1 of 5')).toBeTruthy();
    expect(
      (screen.getByRole('button', { name: 'Find my dish' }) as HTMLButtonElement).disabled,
    ).toBe(true);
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
    expect(screen.getByText('Your match will appear here')).toBeTruthy();
  });

  it('renders the result card and the menu sheet after a match', async () => {
    stubBackend(() => fakeResponse(200, highConfidence));
    render(<App />);
    fillPickers();
    fireEvent.click(screen.getByRole('button', { name: 'Find my dish' }));

    expect(await screen.findByRole('heading', { name: 'Pad Thai with fresh shrimp' })).toBeTruthy();
    await waitFor(() =>
      expect(screen.getByRole('main').getAttribute('data-status')).toBe('result'),
    );
    expect(screen.queryByText('Your match will appear here')).toBeNull();
    expect(screen.getByText('High confidence')).toBeTruthy();
    expect(screen.getByText('See what we read')).toBeTruthy();
    const winnerRow = document.querySelector('.menu__item.is-winner');
    expect(winnerRow?.textContent).toContain('ผัดไทยกุ้งสด');
    expect(winnerRow?.textContent).toContain('78%');
    expect(document.querySelector('.result')?.textContent).not.toMatch(/%/);
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('shows the abstained state when the model declines to pick', async () => {
    stubBackend(() => fakeResponse(200, abstained));
    render(<App />);
    fillPickers();
    fireEvent.click(screen.getByRole('button', { name: 'Find my dish' }));

    expect(await screen.findByText("This dish doesn't seem to be on these menus")).toBeTruthy();
    await waitFor(() =>
      expect(screen.getByRole('main').getAttribute('data-status')).toBe('abstained'),
    );
    expect(screen.getByText('Closest items')).toBeTruthy();
    expect(screen.queryByRole('meter')).toBeNull();
    expect(document.querySelector('.menu__item.is-winner')).toBeNull();
  });
});
