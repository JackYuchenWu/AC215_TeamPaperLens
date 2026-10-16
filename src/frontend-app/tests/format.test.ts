import { describe, expect, it } from 'vitest';
import type { PaperCard } from '../src/api/types';
import { authorLine, metricLabels, pdfName, readUrl } from '../src/lib/format';

const card = (metrics: PaperCard['metrics']) => ({ metrics }) as PaperCard;

describe('authorLine', () => {
  it('adds et al. only when author_count exceeds the names shown', () => {
    expect(authorLine(['A', 'B', 'C'], 7)).toBe('A, B, C et al.');
    expect(authorLine(['A', 'B'], 2)).toBe('A, B');
    expect(authorLine([], 0)).toBe('Unknown authors');
  });
});

describe('metricLabels', () => {
  it('shows both scores for hybrid results, named and rounded', () => {
    const labels = metricLabels(card({ semantic_similarity: 0.85194, keyword_score: 5.1367, reference: 'query_text' }));
    expect(labels).toEqual([
      { name: 'Semantic similarity', value: '0.852', ref: 'vs. your query' },
      { name: 'Keyword score', value: '5.14', ref: 'vs. your query' },
    ]);
  });

  it('skips a score the paper does not have (in only one of the fused lists)', () => {
    const labels = metricLabels(card({ semantic_similarity: null, keyword_score: 3.2, reference: 'seed_paper' }));
    expect(labels.map((l) => l.name)).toEqual(['Keyword score']);
    expect(labels[0].ref).toBe('vs. seed paper');
  });

  it('returns nothing for exact matches without metrics', () => {
    expect(metricLabels(card(null))).toEqual([]);
  });
});

describe('readUrl', () => {
  it('prefers the open-access link, then the publication page', () => {
    expect(readUrl({ open_access: 'https://arxiv.org/pdf/1', publication: 'https://doi.org/x' })).toBe('https://arxiv.org/pdf/1');
    expect(readUrl({ open_access: null, publication: 'https://doi.org/x' })).toBe('https://doi.org/x');
    expect(readUrl({ open_access: null, publication: null })).toBeNull();
  });
});

describe('pdfName', () => {
  it('makes a safe file name from the title', () => {
    expect(pdfName('PaperQA: Retrieval-Augmented Agents?')).toBe('PaperQA_Retrieval-Augmented_Agents.pdf');
    expect(pdfName('???')).toBe('paper.pdf');
  });
});
