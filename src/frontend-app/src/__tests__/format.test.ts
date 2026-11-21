import { describe, expect, it } from 'vitest';
import {
  CONFIDENCE_LABEL,
  clamp01,
  confidenceLevel,
  formatPrice,
  imageFiles,
  languageName,
  pct,
} from '../format';

const file = (name: string, type: string) => new File(['x'], name, { type });

describe('clamp01 and pct', () => {
  it('keeps probabilities inside 0..1 and treats junk as 0', () => {
    expect(clamp01(0.4)).toBe(0.4);
    expect(clamp01(-1)).toBe(0);
    expect(clamp01(7)).toBe(1);
    expect(clamp01(Number.NaN)).toBe(0);
    expect(clamp01(Number.POSITIVE_INFINITY)).toBe(0);
  });

  it('rounds to a whole percentage', () => {
    expect(pct(0.784)).toBe('78%');
    expect(pct(1.5)).toBe('100%');
    expect(pct(0)).toBe('0%');
  });
});

describe('formatPrice', () => {
  it('adds the currency after the number', () => {
    expect(formatPrice(120, 'THB')).toBe('120 THB');
    expect(formatPrice(1234.5, null)).toBe('1,234.5');
  });

  it('returns null when there is no usable price', () => {
    expect(formatPrice(null, 'THB')).toBeNull();
    expect(formatPrice(Number.NaN, 'THB')).toBeNull();
  });
});

describe('languageName', () => {
  it('spells out a known code and upper-cases an unknown one', () => {
    expect(languageName('th')).toBe('Thai');
    expect(languageName('zz')).toBe('ZZ');
    expect(languageName('')).toBe('');
  });

  it('falls back to the code when the browser rejects it', () => {
    expect(languageName('not a code!')).toBe('NOT A CODE!');
  });
});

describe('imageFiles', () => {
  it('keeps images (and type-less files, which some phones send) and drops the rest', () => {
    const kept = imageFiles([
      file('a.png', 'image/png'),
      file('b.txt', 'text/plain'),
      file('c.heic', ''),
    ]);
    expect(kept.map((f) => f.name)).toEqual(['a.png', 'c.heic']);
  });

  it('handles an empty pick', () => {
    expect(imageFiles(null)).toEqual([]);
    expect(imageFiles(undefined)).toEqual([]);
  });
});

describe('confidenceLevel', () => {
  it('passes the three known levels through and reads anything else as medium', () => {
    expect(confidenceLevel('low')).toBe('low');
    expect(confidenceLevel('high')).toBe('high');
    expect(confidenceLevel('very high')).toBe('medium');
    expect(confidenceLevel(undefined)).toBe('medium');
    expect(CONFIDENCE_LABEL.low).toBe('Low confidence');
  });
});
