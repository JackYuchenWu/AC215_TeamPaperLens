import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import ResultCard, { ABSTAIN_MESSAGE } from '../components/ResultCard';
import sample from '../mocks/sample_response.json';
import type { MatchResponse } from '../types';

const base = sample as MatchResponse;

describe('ResultCard', () => {
  it('renders the winner with its percent, section, price and reason', () => {
    render(<ResultCard response={base} />);
    expect(screen.getByRole('heading', { name: 'Pad Thai with fresh shrimp' })).toBeTruthy();
    expect(screen.getByText('ผัดไทยกุ้งสด')).toBeTruthy();
    expect(screen.getByText('78%')).toBeTruthy();
    expect(screen.getByRole('meter').getAttribute('aria-valuenow')).toBe('78');
    expect(screen.getByText('Noodles')).toBeTruthy();
    expect(screen.getByText('120 THB')).toBeTruthy();
    expect(screen.getByText(base.decision.reason as string)).toBeTruthy();
    expect(screen.queryByText(ABSTAIN_MESSAGE)).toBeNull();
  });

  it('lists the next two items under "Also possible" with p_choice', () => {
    render(<ResultCard response={base} />);
    expect(screen.getByText('Also possible')).toBeTruthy();
    expect(screen.getByText('Shrimp fried rice')).toBeTruthy();
    expect(screen.getByText('15%')).toBeTruthy();
    expect(screen.getByText('Rad Na with pork')).toBeTruthy();
    expect(screen.getByText('5%')).toBeTruthy();
    expect(screen.queryByText('Closest items')).toBeNull();
  });

  it('shows the abstain message with the closest items', () => {
    const abstained: MatchResponse = {
      ...base,
      decision: { ...base.decision, winner_id: null, abstained: true, reason: null },
    };
    render(<ResultCard response={abstained} />);
    expect(screen.getByText(ABSTAIN_MESSAGE)).toBeTruthy();
    expect(screen.getByText('Closest items')).toBeTruthy();
    expect(screen.getByText('Pad Thai with fresh shrimp')).toBeTruthy();
    expect(screen.getByText('78%')).toBeTruthy();
    expect(screen.queryByText('Also possible')).toBeNull();
    expect(screen.queryByRole('meter')).toBeNull();
    expect(screen.queryByText(base.decision.reason as string)).toBeNull();
  });

  it('leaves out section, price and reason when they are null', () => {
    const sparse: MatchResponse = {
      ...base,
      decision: { ...base.decision, reason: null },
      ranking: base.ranking.map((r) =>
        r.id === 'm0-01' ? { ...r, section: null, price: null, currency: null } : r,
      ),
    };
    render(<ResultCard response={sparse} />);
    expect(screen.getByRole('heading', { name: 'Pad Thai with fresh shrimp' })).toBeTruthy();
    expect(screen.queryByText('Noodles')).toBeNull();
    expect(screen.queryByText('120 THB')).toBeNull();
    expect(screen.queryByText(base.decision.reason as string)).toBeNull();
  });
});
