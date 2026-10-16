// Contract-shaped stand-in for the PaperLens API, used by `npm run dev:mock`.
// Papers are the real BM25 / SPECTER2 results saved in
// experiments/baseline_v1/sample_queries.json; ranking here is a simple word
// overlap, not SPECTER2. Citation counts are not in that file, so the mock
// derives stable placeholder numbers from each paper id.
import sampleQueries from '@repo/experiments/baseline_v1/sample_queries.json';
import type { Health } from './client';
import { ApiError } from './errors';
import type { PaperCard, PaperResponse, SearchResponse } from './types';

interface RawResult {
  rank: number;
  paper_id: string;
  title: string;
  year: number | null;
  venue: string | null;
  authors: string[];
  url: string | null;
  oa_url: string | null;
  abstract_snippet: string;
  score: number;
  method: string;
}
interface RawSample {
  query: string;
  bm25: RawResult[];
  specter2: RawResult[];
}

const samples = sampleQueries as unknown as RawSample[];

interface MockPaper extends RawResult {
  doi: string | null;
  tokens: Set<string>;
}

const STOP = new Set(
  'a an and are as at be by for from has in is it of on or that the to was were with we our this via using based'.split(' '),
);

function tokenize(text: string): Set<string> {
  return new Set(
    text
      .toLowerCase()
      .replace(/[^a-z0-9\s-]/g, ' ')
      .split(/[\s-]+/)
      .filter((t) => t.length > 1 && !STOP.has(t))
      .map((t) => t.replace(/(ies|es|s)$/, '')),
  );
}

const normalizeTitle = (t: string) => t.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();

const corpus = new Map<string, MockPaper>();
for (const s of samples) {
  for (const r of [...s.specter2, ...s.bm25]) {
    if (corpus.has(r.paper_id)) continue;
    const doi = r.url?.match(/doi\.org\/(10\..+)$/i)?.[1] ?? null;
    corpus.set(r.paper_id, { ...r, doi, tokens: tokenize(`${r.title} ${r.abstract_snippet}`) });
  }
}
const papers = [...corpus.values()];

function overlap(a: Set<string>, b: Set<string>): number {
  let n = 0;
  for (const t of a) if (b.has(t)) n++;
  return a.size === 0 ? 0 : n / Math.sqrt(a.size * Math.max(b.size, 1));
}

function hash(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}

const pdfLike = (url: string | null) =>
  !!url && /(\.pdf($|\?)|\/pdf(\/|$)|arxiv\.org\/pdf\/|\/download\/)/i.test(url);

function downloadOf(p: MockPaper) {
  const available = pdfLike(p.oa_url) || !!p.doi?.toLowerCase().startsWith('10.18653/v1/');
  return available
    ? { available, url: `/api/v1/papers/${p.paper_id}/download`, reason: null }
    : { available, url: null, reason: 'no_open_access_pdf' as const };
}

function toCard(
  p: MockPaper,
  rank: number,
  matchType: PaperCard['match_type'],
  similarity: number | null,
): PaperCard {
  const snippet = p.abstract_snippet.length > 300 ? `${p.abstract_snippet.slice(0, 297)}...` : p.abstract_snippet;
  return {
    paper_id: p.paper_id,
    rank,
    match_type: matchType,
    title: p.title,
    authors: p.authors.slice(0, 3),
    author_count: p.authors.length,
    year: p.year,
    venue: p.venue,
    doi: p.doi,
    abstract_snippet: snippet,
    has_abstract: snippet.length > 0,
    is_open_access: !!p.oa_url,
    metrics:
      similarity === null
        ? null
        : {
            semantic_similarity: Number(similarity.toFixed(4)),
            keyword_score: null,
            reference: matchType === 'related' ? 'seed_paper' : 'query_text',
          },
    links: { details: `/api/v1/papers/${p.paper_id}`, publication: p.url, open_access: p.oa_url },
    download: downloadOf(p),
  };
}

interface StoredSearch {
  id: string;
  pageSize: number;
  queryInfo: SearchResponse['query_info'];
  cards: PaperCard[];
  emptyReason: SearchResponse['empty_reason'];
}
const store = new Map<string, StoredSearch>();

const delay = (min: number, max: number) =>
  new Promise((r) => setTimeout(r, min + Math.random() * (max - min)));

const encodeCursor = (s: string, o: number) => btoa(JSON.stringify({ s, o }));

function page(search: StoredSearch, offset: number, elapsed: number): SearchResponse {
  const results = search.cards.slice(offset, offset + search.pageSize);
  const end = offset + results.length;
  const hasMore = end < search.cards.length;
  return {
    request_id: `req_mock_${Math.random().toString(36).slice(2, 10)}`,
    search_id: search.id,
    query_info: search.queryInfo,
    results,
    pagination: {
      page_size: search.pageSize,
      returned_count: results.length,
      result_count: search.cards.length,
      result_limit: 100,
      limit_reached: search.cards.length === 100,
      has_more: hasMore,
      next_cursor: hasMore ? encodeCursor(search.id, end) : null,
    },
    meta: {
      ranking_method: search.cards.length || search.emptyReason !== 'doi_not_in_corpus' ? 'specter2' : null,
      ranking_policy_version: 'retrieval_policy_v1',
      dataset_version: 'openalex_nlp_v1',
      index_versions: { bm25: null, specter2: 'specter2_index_v1' },
      elapsed_ms: Number(elapsed.toFixed(1)),
      expires_at: new Date(Date.now() + 30 * 60_000).toISOString(),
      query_truncated: false,
    },
    empty_reason: search.emptyReason,
  };
}

/** Papers nearest to a seed, best first, as `related` cards. */
function relatedTo(seed: MockPaper, startRank: number): PaperCard[] {
  return papers
    .filter((p) => p.paper_id !== seed.paper_id)
    .map((p) => ({ p, s: overlap(seed.tokens, p.tokens) }))
    .sort((a, b) => b.s - a.s)
    .slice(0, 99)
    .map(({ p, s }, i) => toCard(p, startRank + i, 'related', 0.74 + Math.min(s, 1) * 0.14));
}

function retrieve(query: string, startRank: number, exclude: Set<string>): PaperCard[] {
  const q = tokenize(query);
  const sample = samples.find((s) => normalizeTitle(s.query) === normalizeTitle(query));
  const scored = new Map<string, number>();
  sample?.specter2.forEach((r) => scored.set(r.paper_id, r.score));
  const minShared = Math.min(2, q.size);
  for (const p of papers) {
    if (scored.has(p.paper_id)) continue;
    let shared = 0;
    for (const t of q) if (p.tokens.has(t)) shared++;
    if (shared >= minShared && shared > 0) scored.set(p.paper_id, 0.72 + Math.min(overlap(q, p.tokens), 1) * 0.1);
  }
  return [...scored.entries()]
    .filter(([id]) => !exclude.has(id))
    .sort((a, b) => b[1] - a[1])
    .slice(0, 100 - startRank + 1)
    .map(([id, s], i) => toCard(corpus.get(id)!, startRank + i, 'retrieved', s));
}

const DOI_RE = /^10\.\d{4,9}\/\S+$/i;

export async function createSearch(rawQuery: string, pageSize: number): Promise<SearchResponse> {
  const started = performance.now();
  await delay(180, 420);
  const query = rawQuery.trim();
  if (!query) throw new ApiError(422, 'invalid_query', 'Enter a DOI, title or text to search.');
  if (query.length > 20000) throw new ApiError(422, 'query_too_long', 'The query is longer than 20,000 characters.');

  const id = `s_mock_${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
  let search: StoredSearch;

  const doiCandidate = query.replace(/^(doi:\s*|https?:\/\/(dx\.)?doi\.org\/)/i, '');
  const looksLikeDoi = /^(doi:|https?:\/\/(dx\.)?doi\.org\/|10\.)/i.test(query);
  const exactTitle = papers.filter((p) => normalizeTitle(p.title) === normalizeTitle(query));

  if (looksLikeDoi) {
    if (!DOI_RE.test(doiCandidate)) throw new ApiError(422, 'invalid_doi', 'That does not look like a valid DOI.', false);
    const seed = papers.find((p) => p.doi?.toLowerCase() === doiCandidate.toLowerCase());
    search = seed
      ? {
          id,
          pageSize,
          queryInfo: { kind: 'doi', exact_match_ids: [seed.paper_id], seed_paper_id: seed.paper_id },
          cards: [toCard(seed, 1, 'exact', null), ...relatedTo(seed, 2)],
          emptyReason: null,
        }
      : {
          id,
          pageSize,
          queryInfo: { kind: 'doi', exact_match_ids: [], seed_paper_id: null },
          cards: [],
          emptyReason: 'doi_not_in_corpus',
        };
  } else if (exactTitle.length === 1) {
    const seed = exactTitle[0];
    search = {
      id,
      pageSize,
      queryInfo: { kind: 'exact_title', exact_match_ids: [seed.paper_id], seed_paper_id: seed.paper_id },
      cards: [toCard(seed, 1, 'exact', null), ...relatedTo(seed, 2)],
      emptyReason: null,
    };
  } else {
    const exact = exactTitle.map((p, i) => toCard(p, i + 1, 'exact', null));
    const cards = [...exact, ...retrieve(query, exact.length + 1, new Set(exact.map((c) => c.paper_id)))];
    search = {
      id,
      pageSize,
      queryInfo: { kind: exact.length ? 'exact_title' : 'text', exact_match_ids: exact.map((c) => c.paper_id), seed_paper_id: null },
      cards,
      emptyReason: cards.length ? null : 'no_relevant_papers',
    };
  }
  store.set(id, search);
  return page(search, 0, performance.now() - started);
}

export async function nextPage(searchId: string, cursor: string): Promise<SearchResponse> {
  const started = performance.now();
  await delay(250, 500);
  const search = store.get(searchId);
  if (!search) throw new ApiError(404, 'search_not_found', 'This search is no longer available.');
  let decoded: { s: string; o: number };
  try {
    decoded = JSON.parse(atob(cursor));
  } catch {
    throw new ApiError(422, 'invalid_cursor', 'The cursor is not valid.');
  }
  if (decoded.s !== searchId) throw new ApiError(422, 'cursor_search_mismatch', 'The cursor belongs to another search.');
  return page(search, decoded.o, performance.now() - started);
}

export async function paper(paperId: string): Promise<PaperResponse> {
  await delay(120, 260);
  const p = corpus.get(paperId);
  if (!p) throw new ApiError(404, 'paper_not_found', 'This paper is not in the PaperLens corpus.');
  const h = hash(p.paper_id);
  const refs = 12 + (h % 60);
  const inRefs = Math.round(refs * (0.15 + ((h >>> 8) % 30) / 100));
  const abstract = p.abstract_snippet.replace(/\.\.\.$/, '…');
  return {
    request_id: `req_mock_${h.toString(36)}`,
    paper: {
      paper_id: p.paper_id,
      doi: p.doi,
      title: p.title,
      authors: p.authors,
      year: p.year,
      publication_date: null,
      publication_type: /arxiv/i.test(p.venue ?? '') ? 'preprint' : /conference|meeting|proceedings|workshop/i.test(p.venue ?? '') ? 'conference-paper' : 'article',
      venue: p.venue,
      abstract,
      has_abstract: abstract.length > 0,
      primary_topic: null,
      is_open_access: !!p.oa_url,
      citation_counts: {
        global_citations: 40 + (h % 2400),
        references: refs,
        in_corpus_references: inRefs,
        in_corpus_citations: (h >>> 4) % 140,
      },
      links: { publication: p.url, open_access: p.oa_url },
      download: downloadOf(p),
    },
    meta: { dataset_version: 'openalex_nlp_v1' },
  };
}

/** In mock mode there is no proxy, so open the known PDF source directly. */
export async function download(downloadUrl: string): Promise<void> {
  const id = downloadUrl.split('/').slice(-2, -1)[0] ?? '';
  const p = corpus.get(id);
  const source = pdfLike(p?.oa_url ?? null)
    ? p!.oa_url!
    : p?.doi?.startsWith('10.18653/v1/')
      ? `https://aclanthology.org/${p.doi.slice('10.18653/v1/'.length)}.pdf`
      : null;
  if (!source) throw new ApiError(409, 'pdf_unavailable', 'No downloadable PDF is known for this paper.');
  window.open(source, '_blank', 'noopener');
}

const bootedAt = Date.now();
export async function health(): Promise<Health> {
  await delay(60, 140);
  const ready = Date.now() - bootedAt > 1400;
  const state = ready ? 'ready' : 'loading';
  const data = {
    request_id: 'req_mock_health',
    status: ready ? ('ready' as const) : ('not_ready' as const),
    service: 'paperlens-api',
    checks: { dataset: 'ready', bm25_index: 'ready', specter2_index: state, query_encoder: state, search_store: 'ready' } as const,
    dataset_version: 'openalex_nlp_v1',
    num_papers: 19082,
  };
  return ready ? { state: 'ready', data } : { state: 'preparing', data };
}

/** A few real papers to suggest in mock mode (DOI and title examples). */
export const mockExamples = {
  doi: papers.find((p) => p.doi)?.doi ?? null,
  title: papers[0]?.title ?? null,
};
