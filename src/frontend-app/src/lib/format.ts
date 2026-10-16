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

/** Every score the card has: hybrid results carry both, single-method results one. */
export function metricLabels(card: PaperCard): { name: string; value: string; ref: string }[] {
  const m = card.metrics;
  if (!m) return [];
  const ref = m.reference === 'seed_paper' ? 'vs. seed paper' : 'vs. your query';
  const out = [];
  if (m.semantic_similarity !== null) out.push({ name: 'Semantic similarity', value: m.semantic_similarity.toFixed(3), ref });
  if (m.keyword_score !== null) out.push({ name: 'Keyword score', value: m.keyword_score.toFixed(2), ref });
  return out;
}

export const pdfName = (title: string) =>
  `${title.replace(/[^\w\s-]/g, '').trim().replace(/\s+/g, '_').slice(0, 80) || 'paper'}.pdf`;
