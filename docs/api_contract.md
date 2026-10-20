# PaperLens API Contract

Implemented in `src/api-service` (`paperlens_api`); run and test instructions are in [api.md](api.md). Example origin: `http://localhost:8000`. Examples use fictional papers.

The user types one search string (DOI, title, or free text). The frontend carries `paper_id`, `search_id` and cursors itself; users never enter them.

```mermaid
sequenceDiagram
    participant F as Frontend
    participant A as API
    F->>A: GET /health
    A-->>F: ready / not_ready
    F->>A: POST /api/v1/searches
    A-->>F: first batch + search_id + next_cursor
    F->>A: GET /api/v1/searches/{search_id}/results?cursor=...
    A-->>F: next batch
    F->>A: GET /api/v1/papers/{paper_id}
    A-->>F: full metadata
    F->>A: GET /api/v1/papers/{paper_id}/download
    A-->>F: PDF or JSON error
```

| Method | Path | Success | Used by |
|---|---|---|---|
| `POST` | `/api/v1/searches` | `201` | Search bar |
| `GET` | `/api/v1/searches/{search_id}/results?cursor=` | `200` | Infinite scroll |
| `GET` | `/api/v1/papers/{paper_id}` | `200` | Details view |
| `GET` | `/api/v1/papers/{paper_id}/download` | `200` | Download PDF button |
| `GET` | `/health` | `200` / `503` | App startup |

General rules:

- Every response is JSON except a successful PDF download.
- Every documented key is always present; `null` means unavailable.
- Relative URLs resolve against the API origin.
- Every response carries an `X-Request-ID` header equal to the body's `request_id`.

## 1. Start a search: `POST /api/v1/searches`

Body must be `Content-Type: application/json`, at most 1,000,000 bytes, and contain no other keys.

| Field | Type | Rules |
|---|---|---|
| `query` | string, required | DOI, title or text; not blank; max 20,000 chars. A DOI may be bare, `doi:`-prefixed or a `doi.org` URL. |
| `page_size` | integer, optional | `1`–`50`, default `20`. |

The ranking method is set by server config, not by the request.

```json
{ "query": "10.5555/paperlens.001", "page_size": 1 }
```

Response `201`:

```json
{
  "request_id": "req_001",
  "search_id": "s_example_001",
  "query_info": { "kind": "doi", "exact_match_ids": ["W1000000001"], "seed_paper_id": "W1000000001" },
  "results": [
    {
      "paper_id": "W1000000001",
      "rank": 1,
      "match_type": "exact",
      "title": "Citation-Aware Scientific Paper Discovery",
      "authors": ["Alex Chen", "Sam Rivera", "Maya Patel"],
      "author_count": 5,
      "year": 2024,
      "venue": "Example NLP Conference",
      "doi": "10.5555/paperlens.001",
      "abstract_snippet": "We investigate how textual and citation relationships support scientific paper discovery.",
      "has_abstract": true,
      "is_open_access": true,
      "metrics": null,
      "links": {
        "details": "/api/v1/papers/W1000000001",
        "publication": "https://publisher.example/papers/001",
        "open_access": "https://repository.example/papers/001"
      },
      "download": { "available": true, "url": "/api/v1/papers/W1000000001/download", "reason": null }
    }
  ],
  "pagination": {
    "page_size": 1, "returned_count": 1, "result_count": 2, "result_limit": 100,
    "limit_reached": false, "has_more": true, "next_cursor": "cursor_example_next"
  },
  "meta": {
    "ranking_method": "hybrid",
    "ranking_policy_version": "retrieval_policy_v2",
    "dataset_version": "openalex_nlp_v1",
    "index_versions": { "bm25": "bm25_v1", "specter2": "specter2_index_v1" },
    "elapsed_ms": 82.4,
    "expires_at": "2026-10-14T19:30:00Z",
    "query_truncated": false
  },
  "empty_reason": null
}
```

| Field | Type | Meaning |
|---|---|---|
| `request_id` | string | ID of this HTTP request. |
| `search_id` | string | ID of the stored result list; used to load more. |
| `query_info.kind` | string | `doi`, `exact_title` or `text`. Approximate titles count as `text`. |
| `query_info.exact_match_ids` | string[] | Exact matches in display order; `[]` if none. |
| `query_info.seed_paper_id` | string \| null | The exact match, when there is exactly one. Related papers are found from it. |
| `results` | card[] | Cards in rank order (see below). |
| `pagination.page_size` | integer | Batch size for this search. |
| `pagination.returned_count` | integer | Cards in this response. |
| `pagination.result_count` | integer | Total retained papers, exact matches included. |
| `pagination.result_limit` | integer | Retention cap, `100`. |
| `pagination.limit_reached` | boolean | `result_count == result_limit`. |
| `pagination.has_more` | boolean | Whether another batch exists. |
| `pagination.next_cursor` | string \| null | Cursor for the next batch; `null` at the end. |
| `meta.ranking_method` | string \| null | `hybrid` (default), `specter2` or `bm25`; `null` if no retrieval ran. |
| `meta.ranking_policy_version` | string | `retrieval_policy_v2`: rank fusion of SPECTER2 and BM25, no citation or graph signals. |
| `meta.dataset_version` | string | Dataset used. |
| `meta.index_versions.bm25` | string \| null | BM25 index used, or `null`. |
| `meta.index_versions.specter2` | string \| null | Vector index used, or `null`. |
| `meta.elapsed_ms` | number | Server time for this request, ms. |
| `meta.expires_at` | string | Expiry, UTC `YYYY-MM-DDTHH:MM:SSZ`. |
| `meta.query_truncated` | boolean | Whether the encoder shortened the query. |
| `empty_reason` | string \| null | `doi_not_in_corpus`, `no_relevant_papers`, or `null` when results exist. |

A well-formed DOI that is not in the corpus still returns `201`. The response has `results: []`, `result_count: 0`, `has_more: false`, `next_cursor: null` and `empty_reason: "doi_not_in_corpus"`.

### Card (`results[]`)

| Field | Type | Meaning |
|---|---|---|
| `paper_id` | string | Internal ID for details and download. |
| `rank` | integer | 1-based position in the whole search; continues across batches. |
| `match_type` | string | `exact` (matches the query), `related` (to the seed paper) or `retrieved` (by query text). |
| `title` | string | Title. |
| `authors` | string[] | First 3 authors; `[]` if unknown. |
| `author_count` | integer | Total authors. Show "et al." when it exceeds `authors.length`. |
| `year` | integer \| null | Publication year. |
| `venue` | string \| null | Journal, conference or repository. |
| `doi` | string \| null | DOI without URL prefix. |
| `abstract_snippet` | string | Abstract preview, max 300 chars; `""` if none. |
| `has_abstract` | boolean | Whether an abstract exists. |
| `is_open_access` | boolean | Open-access flag from metadata. |
| `metrics` | object \| null | `null` for `exact` cards; otherwise all three keys below are present. |
| `metrics.semantic_similarity` | number \| null | Cosine similarity, `-1` to `1`. |
| `metrics.keyword_score` | number \| null | BM25 score, positive. |
| `metrics.reference` | string | `seed_paper` or `query_text`: what the scores compare against. |
| `links.details` | string | Relative details URL. |
| `links.publication` | string \| null | Publisher page. |
| `links.open_access` | string \| null | Free-to-read page or document. |
| `download.available` | boolean | Whether a PDF source is known. |
| `download.url` | string \| null | Relative download URL when available. |
| `download.reason` | string \| null | `no_open_access_pdf` when unavailable, else `null`. |

With hybrid ranking a card may carry one score or both, depending on which method's list it came from. Scores are not percentages, so label them by metric name. Keep the server's order: hybrid rank comes from fusing ranks, not from either score.

Card UI: show an "Exact match" badge for `exact`. "Read paper" opens `links.open_access`, falling back to `links.publication`. "Download PDF" is enabled only when `download.available` is true; open access alone does not imply a PDF.

## 2. Load more: `GET /api/v1/searches/{search_id}/results?cursor={cursor}`

| Parameter | In | Rules |
|---|---|---|
| `search_id` | path | From the initial response. |
| `cursor` | query, required | `pagination.next_cursor`, unchanged and URL-encoded. No other query parameters are accepted. |

```http
GET /api/v1/searches/s_example_001/results?cursor=cursor_example_next
```

Response `200` has the same shape as section 1, and the batch size stays fixed. Abridged example of the last batch:

```json
{
  "request_id": "req_002",
  "search_id": "s_example_001",
  "query_info": { "kind": "doi", "exact_match_ids": ["W1000000001"], "seed_paper_id": "W1000000001" },
  "results": [
    {
      "paper_id": "W1000000002", "rank": 2, "match_type": "related",
      "metrics": { "semantic_similarity": 0.84, "keyword_score": null, "reference": "seed_paper" }
    }
  ],
  "pagination": {
    "page_size": 1, "returned_count": 1, "result_count": 2, "result_limit": 100,
    "limit_reached": false, "has_more": false, "next_cursor": null
  }
}
```

The real response contains every card, `meta` and `empty_reason` key from section 1.

Append `results` and stop when `has_more` is false. Order is stable, and replaying a cursor returns the same batch. Searches are held in server memory for 30 minutes. On `404 search_not_found` or `410 search_expired`, start a new search.

## 3. Paper details: `GET /api/v1/papers/{paper_id}`

```http
GET /api/v1/papers/W1000000001
```

Response `200`:

```json
{
  "request_id": "req_003",
  "paper": {
    "paper_id": "W1000000001",
    "doi": "10.5555/paperlens.001",
    "title": "Citation-Aware Scientific Paper Discovery",
    "authors": ["Alex Chen", "Sam Rivera", "Maya Patel", "Robin Wang", "Jamie Brown"],
    "year": 2024,
    "publication_date": "2024-07-15",
    "publication_type": "conference-paper",
    "venue": "Example NLP Conference",
    "abstract": "We investigate how textual and citation relationships support scientific paper discovery.",
    "has_abstract": true,
    "primary_topic": "Natural Language Processing Techniques",
    "is_open_access": true,
    "citation_counts": { "global_citations": 124, "references": 32, "in_corpus_references": 18, "in_corpus_citations": 56 },
    "links": { "publication": "https://publisher.example/papers/001", "open_access": "https://repository.example/papers/001" },
    "download": { "available": true, "url": "/api/v1/papers/W1000000001/download", "reason": null }
  },
  "meta": { "dataset_version": "openalex_nlp_v1" }
}
```

`paper.paper_id`, `doi`, `title`, `year`, `venue`, `has_abstract`, `is_open_access`, `links.*` and `download.*` are as on a card. The remaining fields:

| Field | Type | Meaning |
|---|---|---|
| `paper.authors` | string[] | All authors. |
| `paper.publication_date` | string \| null | `YYYY-MM-DD`. |
| `paper.publication_type` | string \| null | e.g. `article`, `conference-paper`, `preprint`. |
| `paper.abstract` | string | Full abstract; `""` if none. |
| `paper.primary_topic` | string \| null | Primary topic. |
| `paper.citation_counts.global_citations` | integer | OpenAlex citation count at ingestion. |
| `paper.citation_counts.references` | integer | Outgoing references, all. |
| `paper.citation_counts.in_corpus_references` | integer | Outgoing references inside the corpus. |
| `paper.citation_counts.in_corpus_citations` | integer | Incoming citations from inside the corpus. |
| `meta.dataset_version` | string | Dataset version. |

The details response has no `links.details`, `rank` or `metrics`; those belong to the search card. Citation counts are `0` when unknown. An unknown ID returns `404 paper_not_found`.

## 4. Download PDF: `GET /api/v1/papers/{paper_id}/download`

Response `200` body is the PDF bytes, with these headers:

```http
Content-Type: application/pdf
Content-Disposition: attachment; filename="W1000000001.pdf"
X-Request-ID: req_004
```

Error cases:

- `404 paper_not_found`: unknown ID.
- `409 pdf_unavailable`: no PDF source is known.
- `502 pdf_upstream_error`: the source failed, returned something other than a PDF, or exceeded the size limit.
- `504 pdf_timeout`: the source timed out.

## 5. Readiness: `GET /health`

Returns `200` when ready. Otherwise it returns `503` with the same shape and `status: "not_ready"`; the frontend shows a "preparing" state and retries.

```json
{
  "request_id": "req_005",
  "status": "ready",
  "service": "paperlens-api",
  "checks": { "dataset": "ready", "bm25_index": "ready", "specter2_index": "ready", "query_encoder": "ready", "search_store": "ready" },
  "dataset_version": "openalex_nlp_v1",
  "num_papers": 19082
}
```

| Field | Type | Meaning |
|---|---|---|
| `status` | string | `ready` or `not_ready`. |
| `service` | string | `paperlens-api`. |
| `checks.{dataset, bm25_index, specter2_index, query_encoder, search_store}` | string | Each `ready`, `loading`, `unavailable` or `failed`. |
| `dataset_version` | string \| null | `null` before loading. |
| `num_papers` | integer \| null | `null` before loading. |

## Errors

Every error except the `/health` `503` uses this shape:

```json
{
  "request_id": "req_006",
  "error": { "code": "invalid_page_size", "message": "page_size must be an integer between 1 and 50.", "field": "page_size", "retryable": false }
}
```

| Field | Type | Meaning |
|---|---|---|
| `error.code` | string | Machine-readable code (table below). |
| `error.message` | string | Text the frontend can show to the user. |
| `error.field` | string \| null | The offending field or parameter, or `null`. |
| `error.retryable` | boolean | Whether retrying the same request later may succeed. |

| Status | Codes | Cause / action |
|---|---|---|
| `400` | `invalid_json` | Body is not valid JSON, or is not a JSON object. |
| `404` | `paper_not_found`, `search_not_found`, `route_not_found` | Unknown paper, search or route. For an unknown search, start a new one. |
| `405` | `method_not_allowed` | Wrong HTTP method. |
| `409` | `pdf_unavailable` | No PDF. Keep "Read paper" if a link exists. |
| `410` | `search_expired` | Start a new search. |
| `413` | `request_too_large` | Body exceeds 1,000,000 bytes. |
| `415` | `unsupported_media_type` | Content type is not `application/json`. |
| `422` | `invalid_query`, `query_too_long`, `invalid_doi`, `invalid_page_size`, `unknown_field`, `invalid_parameter`, `invalid_cursor`, `cursor_search_mismatch` | Fix the field named in `error.field`. `invalid_doi` means the query looks like a DOI but is malformed. A missing `cursor` gives `invalid_parameter`. |
| `500` | `internal_error` | Server failure. |
| `502` | `pdf_upstream_error` | PDF source failed. |
| `503` | `service_not_ready`, `search_capacity_exceeded` | Retry later. `service_not_ready` has `retryable: false` if startup failed. |
| `504` | `pdf_timeout` | Retry later. |
