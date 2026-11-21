import { render, renderHook, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import RankingList from '../components/RankingList';
import StatusLine from '../components/StatusLine';
import { useObjectUrl } from '../useObjectUrl';
import { highConfidence } from './fixtures';

describe('RankingList', () => {
  it('renders nothing for an empty list', () => {
    const { container } = render(<RankingList title="Also possible" items={[]} />);
    expect(container.innerHTML).toBe('');
  });

  it('lists english names, with the original only when it differs', () => {
    const [first, second] = highConfidence.ranking;
    const items = [first, { ...second, name_original: second.name_english }];
    const { container } = render(<RankingList title="Also possible" items={items} />);
    expect(screen.getByRole('heading', { name: 'Also possible' })).toBeTruthy();
    expect(screen.getAllByRole('listitem')).toHaveLength(2);
    expect(container.querySelectorAll('.ranking__original')).toHaveLength(1);
    expect(container.textContent).not.toMatch(/%/);
  });
});

describe('StatusLine', () => {
  it('renders nothing without a message', () => {
    const { container } = render(<StatusLine message={null} />);
    expect(container.innerHTML).toBe('');
  });

  it('announces errors as alerts and notes as status', () => {
    const { rerender } = render(<StatusLine message="Something went wrong" />);
    expect(screen.getByRole('alert').textContent).toBe('Something went wrong');
    rerender(<StatusLine message="Waking the models up" tone="muted" />);
    expect(screen.getByRole('status').className).toContain('status--muted');
  });
});

describe('useObjectUrl', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('creates a preview URL for a file and revokes it when the file goes away', () => {
    const create = vi.fn(() => 'blob:preview-1');
    const revoke = vi.fn();
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: create, revokeObjectURL: revoke }));
    const file = new File(['x'], 'dish.png', { type: 'image/png' });

    const { result, rerender } = renderHook(({ f }) => useObjectUrl(f), {
      initialProps: { f: file as File | null },
    });
    expect(result.current).toBe('blob:preview-1');
    rerender({ f: null });
    expect(result.current).toBeNull();
    expect(revoke).toHaveBeenCalledWith('blob:preview-1');
  });
});
