// Types mirror docs/api_contract.md field for field. `null` means unavailable.

export type QueryKind = 'doi' | 'exact_title' | 'text';
export type MatchType = 'exact' | 'related' | 'retrieved';
export type EmptyReason = 'doi_not_in_corpus' | 'no_relevant_papers';

export interface Download {
  available: boolean;
  url: string | null;
  reason: 'no_open_access_pdf' | null;
}

export interface Metrics {
  semantic_similarity: number | null;
  keyword_score: number | null;
  reference: 'seed_paper' | 'query_text';
}

export interface PaperCard {
  paper_id: string;
  rank: number;
  match_type: MatchType;
  title: string;
  authors: string[];
  author_count: number;
  year: number | null;
  venue: string | null;
  doi: string | null;
  abstract_snippet: string;
  has_abstract: boolean;
  is_open_access: boolean;
  metrics: Metrics | null;
  links: { details: string; publication: string | null; open_access: string | null };
  download: Download;
}

export interface SearchResponse {
  request_id: string;
  search_id: string;
  query_info: {
    kind: QueryKind;
    exact_match_ids: string[];
    seed_paper_id: string | null;
  };
  results: PaperCard[];
  pagination: {
    page_size: number;
    returned_count: number;
    result_count: number;
    result_limit: number;
    limit_reached: boolean;
    has_more: boolean;
    next_cursor: string | null;
  };
  meta: {
    ranking_method: 'hybrid' | 'bm25' | 'specter2' | null;
    ranking_policy_version: string;
    dataset_version: string;
    index_versions: { bm25: string | null; specter2: string | null };
    elapsed_ms: number;
    expires_at: string;
    query_truncated: boolean;
  };
  empty_reason: EmptyReason | null;
}

export interface PaperDetails {
  paper_id: string;
  doi: string | null;
  title: string;
  authors: string[];
  year: number | null;
  publication_date: string | null;
  publication_type: string | null;
  venue: string | null;
  abstract: string;
  has_abstract: boolean;
  primary_topic: string | null;
  is_open_access: boolean;
  citation_counts: {
    global_citations: number;
    references: number;
    in_corpus_references: number;
    in_corpus_citations: number;
  };
  links: { publication: string | null; open_access: string | null };
  download: Download;
}

export interface PaperResponse {
  request_id: string;
  paper: PaperDetails;
  meta: { dataset_version: string };
}

export type CheckState = 'ready' | 'loading' | 'unavailable' | 'failed';

export interface HealthResponse {
  request_id: string;
  status: 'ready' | 'not_ready';
  service: string;
  checks: {
    dataset: CheckState;
    bm25_index: CheckState;
    specter2_index: CheckState;
    query_encoder: CheckState;
    search_store: CheckState;
  };
  dataset_version: string | null;
  num_papers: number | null;
}

export interface ApiErrorBody {
  request_id: string;
  error: { code: string; message: string; field: string | null; retryable: boolean };
}
