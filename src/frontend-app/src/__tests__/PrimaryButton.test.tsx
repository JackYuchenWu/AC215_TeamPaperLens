import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import PrimaryButton, { workingStage } from '../components/PrimaryButton';

describe('workingStage', () => {
  it('walks through gate, read and match by elapsed time', () => {
    expect(workingStage(0, 2)).toEqual({ status: 'gating', label: 'Checking photos…' });
    expect(workingStage(999, 2).status).toBe('gating');
    expect(workingStage(1000, 2)).toEqual({ status: 'reading', label: 'Reading 2 menus…' });
    expect(workingStage(2500, 1).label).toBe('Reading 1 menu…');
    expect(workingStage(4799, 3).status).toBe('reading');
    expect(workingStage(4800, 3)).toEqual({ status: 'matching', label: 'Matching…' });
    expect(workingStage(60000, 3).status).toBe('matching');
  });

  it('respects a custom estimate', () => {
    expect(workingStage(5000, 1, 10000).status).toBe('reading');
    expect(workingStage(8000, 1, 10000).status).toBe('matching');
  });
});

describe('PrimaryButton', () => {
  it('ignores clicks while busy and keeps the stage text', () => {
    const onClick = vi.fn();
    render(<PrimaryButton label="Matching…" busy onClick={onClick} />);
    const button = screen.getByRole('button', { name: 'Matching…' });
    fireEvent.click(button);
    expect(onClick).not.toHaveBeenCalled();
    expect(button.getAttribute('aria-busy')).toBe('true');
  });

  it('calls onClick when ready', () => {
    const onClick = vi.fn();
    render(<PrimaryButton label="Find my dish" onClick={onClick} />);
    fireEvent.click(screen.getByRole('button', { name: 'Find my dish' }));
    expect(onClick).toHaveBeenCalledTimes(1);
  });
});
