import type { PaperCard } from '../api/types';

export const fmtInt = (n: number) => n.toLocaleString('en-US');

/** "A, B, C et al." using author_count to decide on et al. */
export function authorLine(authors: string[], total: number): string {
  if (authors.length === 0) return 'Unknown authors';
  const shown = authors.join(', ');
  return total > authors.length ? `${shown} et al.` : shown;
}

/** Read paper prefers the open-access link, then the publication page. */
export const readUrl = (links: { publication: string | null; open_access: string | null }) =>
  links.open_access ?? links.publication;

export function metricLabel(card: PaperCard): { name: string; value: string; ref: string } | null {
  const m = card.metrics;
  if (!m) return null;
  const ref = m.reference === 'seed_paper' ? 'vs. seed paper' : 'vs. your query';
  if (m.semantic_similarity !== null) return { name: 'Semantic similarity', value: m.semantic_similarity.toFixed(3), ref };
  if (m.keyword_score !== null) return { name: 'Keyword score', value: m.keyword_score.toFixed(2), ref };
  return null;
}

export const pdfName = (title: string) =>
  `${title.replace(/[^\w\s-]/g, '').trim().replace(/\s+/g, '_').slice(0, 80) || 'paper'}.pdf`;
