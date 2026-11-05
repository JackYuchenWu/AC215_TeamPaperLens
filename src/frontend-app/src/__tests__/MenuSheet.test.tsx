import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import MenuSheet from '../components/MenuSheet';
import { abstained, highConfidence } from './fixtures';

const rows = () => Array.from(document.querySelectorAll('.menu__item'));
const rowFor = (name: string) => rows().find((r) => r.textContent?.includes(name));

describe('MenuSheet', () => {
  it('is closed by default and lists every menu with its language', () => {
    render(
      <MenuSheet
        menus={highConfidence.menus}
        ranking={highConfidence.ranking}
        winnerId="m0-01"
        winnerMenuIndex={0}
        level="high"
      />,
    );
    const details = document.querySelector('details') as HTMLDetailsElement;
    expect(details.open).toBe(false);
    expect(screen.getByText('See what we read')).toBeTruthy();
    expect(screen.getByText('Menu 1').parentElement?.textContent).toContain('Thai');
    expect(rows()).toHaveLength(4);
  });

  it('shows the model percentage per ranked item and a dash for the rest', () => {
    render(
      <MenuSheet
        menus={highConfidence.menus}
        ranking={highConfidence.ranking}
        winnerId="m0-01"
        winnerMenuIndex={0}
        level="high"
      />,
    );
    expect(rowFor('Pad Thai with fresh shrimp')?.querySelector('.menu__pct')?.textContent).toBe(
      '78%',
    );
    expect(rowFor('Shrimp fried rice')?.querySelector('.menu__pct')?.textContent).toBe('15%');
    expect(rowFor('Rad Na with pork')?.querySelector('.menu__pct')?.textContent).toBe('5%');
    expect(rowFor('Thai iced tea')?.querySelector('.menu__pct')?.textContent).toBe('–');
    expect(rowFor('Pad Thai with fresh shrimp')?.textContent).toContain('120 THB');
    expect(rowFor('Pad Thai with fresh shrimp')?.textContent).toContain('ผัดไทยกุ้งสด');
  });

  it('highlights the winner and carries the confidence colour class', () => {
    render(
      <MenuSheet
        menus={highConfidence.menus}
        ranking={highConfidence.ranking}
        winnerId="m0-01"
        winnerMenuIndex={0}
        level="high"
      />,
    );
    const winner = rowFor('Pad Thai with fresh shrimp');
    expect(winner?.classList.contains('is-winner')).toBe(true);
    expect(winner?.getAttribute('aria-current')).toBe('true');
    expect(document.querySelectorAll('.is-winner')).toHaveLength(1);
    expect(document.querySelector('details')?.className).toContain('conf--high');
  });

  it('highlights nothing when the model abstained', () => {
    render(
      <MenuSheet
        menus={abstained.menus}
        ranking={abstained.ranking}
        winnerId={null}
        winnerMenuIndex={null}
        level={null}
      />,
    );
    expect(document.querySelectorAll('.is-winner')).toHaveLength(0);
    expect(document.querySelector('details')?.className).not.toMatch(/conf--/);
    expect(rowFor('Pad Thai with fresh shrimp')?.querySelector('.menu__pct')?.textContent).toBe(
      '22%',
    );
  });
});
