import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import ResultCard, { ABSTAIN_MESSAGE } from '../components/ResultCard';
import type { MatchResponse } from '../types';
import { abstained, highConfidence, lowConfidence } from './fixtures';

const fill = () => document.querySelector('.conf__fill') as HTMLElement | null;
const confClass = () => document.querySelector('.conf')?.className ?? '';

describe('ResultCard', () => {
  it('shows the winner with its names, section and price, and no percentage', () => {
    const { container } = render(<ResultCard response={highConfidence} />);
    expect(screen.getByText('Best match')).toBeTruthy();
    expect(screen.getByRole('heading', { name: 'Pad Thai with fresh shrimp' })).toBeTruthy();
    expect(screen.getByText('ผัดไทยกุ้งสด')).toBeTruthy();
    expect(screen.getByText('Noodles')).toBeTruthy();
    expect(screen.getByText('120 THB')).toBeTruthy();
    expect(screen.queryByText(ABSTAIN_MESSAGE)).toBeNull();
    expect(container.textContent).not.toMatch(/%/);
  });

  it("uses the menu's currency when the item has none", () => {
    const response: MatchResponse = {
      ...highConfidence,
      ranking: highConfidence.ranking.map((r) => ({ ...r, currency: null })),
    };
    render(<ResultCard response={response} />);
    expect(screen.getByText('120 THB')).toBeTruthy();
  });

  it('fills the bar from confidence_score and colours it by confidence_level', () => {
    render(<ResultCard response={highConfidence} />);
    expect(screen.getByText('High confidence')).toBeTruthy();
    expect(confClass()).toContain('conf--high');
    expect(fill()?.style.width).toBe('78%');
    const meter = screen.getByRole('meter');
    expect(meter.getAttribute('aria-valuenow')).toBe('0.78');
    expect(meter.getAttribute('aria-valuetext')).toBe('High confidence');
  });

  it('shows a short red bar for the low-confidence case', () => {
    const { container } = render(<ResultCard response={lowConfidence} />);
    expect(screen.getByText('Low confidence')).toBeTruthy();
    expect(confClass()).toContain('conf--low');
    expect(confClass()).not.toContain('conf--high');
    expect(fill()?.style.width).toBe('20%');
    expect(container.textContent).not.toMatch(/%/);
  });

  it('uses the medium colour for the middle band', () => {
    const medium: MatchResponse = {
      ...highConfidence,
      decision: {
        ...highConfidence.decision,
        perplexity: 2,
        confidence_score: 0.5,
        confidence_level: 'medium',
      },
    };
    render(<ResultCard response={medium} />);
    expect(screen.getByText('Medium confidence')).toBeTruthy();
    expect(confClass()).toContain('conf--medium');
    expect(fill()?.style.width).toBe('50%');
  });

  it('lists the next two names under "Also possible" without numbers', () => {
    render(<ResultCard response={highConfidence} />);
    expect(screen.getByText('Also possible')).toBeTruthy();
    const rows = document.querySelectorAll('.ranking li');
    expect(rows).toHaveLength(2);
    expect(rows[0].textContent).toContain('Shrimp fried rice');
    expect(rows[0].textContent).toContain('ข้าวผัดกุ้ง');
    expect(rows[1].textContent).toContain('Rad Na with pork');
    expect(rows[0].textContent).not.toMatch(/%/);
    expect(screen.queryByText('Closest items')).toBeNull();
  });

  it('shows the abstain headline with three closest names, no bar and no numbers', () => {
    const { container } = render(<ResultCard response={abstained} />);
    expect(screen.getByText(ABSTAIN_MESSAGE)).toBeTruthy();
    expect(screen.getByText('Closest items')).toBeTruthy();
    const rows = document.querySelectorAll('.ranking li');
    expect(rows).toHaveLength(3);
    expect(rows[0].textContent).toContain('Pad Thai with fresh shrimp');
    expect(screen.queryByText('Best match')).toBeNull();
    expect(screen.queryByText('Also possible')).toBeNull();
    expect(screen.queryByRole('meter')).toBeNull();
    expect(screen.queryByText(/confidence/i)).toBeNull();
    expect(container.textContent).not.toMatch(/%/);
  });

  it('leaves out the chips and the original name when there is nothing to show', () => {
    const sparse: MatchResponse = {
      ...highConfidence,
      decision: { ...highConfidence.decision, reason: null },
      ranking: highConfidence.ranking.map((r) =>
        r.id === 'm0-01'
          ? { ...r, name_original: r.name_english, section: null, price: null, currency: null }
          : r,
      ),
    };
    render(<ResultCard response={sparse} />);
    expect(screen.getByRole('heading', { name: 'Pad Thai with fresh shrimp' })).toBeTruthy();
    expect(screen.getAllByText('Pad Thai with fresh shrimp')).toHaveLength(1);
    expect(document.querySelector('.chips')).toBeNull();
    expect(screen.queryByText('Noodles')).toBeNull();
    expect(screen.queryByText('120 THB')).toBeNull();
    expect(screen.queryByText(highConfidence.decision.reason as string)).toBeNull();
  });
});
