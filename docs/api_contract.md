# PaperLens API: Requests and Responses

**Status:** Implemented in `services/api` (2026-10-14). Run, test and design notes: [api.md](api.md).  
**Example API origin:** `http://localhost:8000`.

The frontend sends one search string: a DOI, exact/approximate title, or other text. Paper IDs are carried automatically by the frontend; users do not enter them. All examples use fictional papers and URLs.

## Interaction graph

```mermaid
sequenceDiagram
    participant U as User
    participant F as Frontend
    participant A as PaperLens API
    U->>F: Open application
    F->>A: GET /health
    A-->>F: Ready or not ready
    U->>F: Submit DOI, title, or text
    F->>A: POST /api/v1/searches
    A-->>F: First batch + search_id + cursor
    U->>F: Scroll near bottom
    F->>A: GET /api/v1/searches/{search_id}/results?cursor=...
    A-->>F: Next batch + next cursor
    U->>F: Open paper details
    F->>A: GET /api/v1/papers/{paper_id}
    A-->>F: Complete stored metadata
    U->>F: Download PDF
    F->>A: GET /api/v1/papers/{paper_id}/download
    A-->>F: PDF attachment or JSON error
```

## Endpoints

| Method | Endpoint | Used by |
|---|---|---|
| `POST` | `/api/v1/searches` | Search bar |
| `GET` | `/api/v1/searches/{search_id}/results?cursor=...` | Infinite scroll / Load more |
| `GET` | `/api/v1/papers/{paper_id}` | Paper details view |
| `GET` | `/api/v1/papers/{paper_id}/download` | Download PDF button |
| `GET` | `/health` | Startup readiness check |

All responses are JSON except successful PDF downloads. All documented response keys are present; `null` means unavailable. Resolve relative URLs against the API origin.

## 1. Start a search

**`POST /api/v1/searches`** — returns the first batch of paper cards.

### Request

Send `Content-Type: application/json`.

The examples use `page_size: 1` to keep responses short. The app normally sends `20`.

```json
{
  "query": "10.5555/paperlens.001",
  "page_size": 1
}
```

| Field | Type | Values / meaning |
|---|---|---|
| `query` | string, required | DOI, title, or text. Nonempty; maximum 20,000 characters. |
| `page_size` | integer, optional | Papers per batch. Default `20`; allowed `1`–`50`. |

The same request accepts a title or idea by changing only `query`. No retrieval-method parameter is needed.

### Response: `201 Created`

This returns the first of two recommendations:

```json
{
  "request_id": "req_001",
  "search_id": "s_example_001",
  "query_info": {
    "kind": "doi",
    "exact_match_ids": ["W1000000001"],
    "seed_paper_id": "W1000000001"
  },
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
      "download": {
        "available": true,
        "url": "/api/v1/papers/W1000000001/download",
        "reason": null
      }
    }
  ],
  "pagination": {
    "page_size": 1,
    "returned_count": 1,
    "result_count": 2,
    "result_limit": 100,
    "limit_reached": false,
    "has_more": true,
    "next_cursor": "cursor_example_next"
  },
  "meta": {
    "ranking_method": "hybrid",
    "ranking_policy_version": "retrieval_policy_v2",
    "dataset_version": "openalex_nlp_v1",
    "index_versions": {
      "bm25": "bm25_v1",
      "specter2": "specter2_index_v1"
    },
    "elapsed_ms": 82.4,
    "expires_at": "2026-10-14T19:30:00Z",
    "query_truncated": false
  },
  "empty_reason": null
}
```

### Search response fields

Dot notation below identifies nested keys; for example, `pagination.page_size` means `page_size` inside `pagination`.

| Field | Type | Values / meaning |
|---|---|---|
| `request_id` | string | Identifies this HTTP request for debugging. |
| `search_id` | string | Identifies this search's result list. Use it to load more. |
| `query_info` | object | Describes how the query was used. |
| `query_info.kind` | string | `doi`, `exact_title`, or `text`; approximate titles count as `text`. |
| `query_info.exact_match_ids` | string[] | IDs retained as exact matches, in display order; `[]` if none. |
| `query_info.seed_paper_id` | string or null | Unique exact paper used to find related papers; otherwise `null`. |
| `results` | object[] | Cards in this batch, ordered by rank. See the card fields below. |
| `pagination` | object | Batch and continuation information. |
| `pagination.page_size` | integer | Maximum papers per batch for this search. |
| `pagination.returned_count` | integer | Number of cards in this response. |
| `pagination.result_count` | integer | Total papers retained for this search, including exact matches. |
| `pagination.result_limit` | integer | Maximum retained recommendations; currently `100`. |
| `pagination.limit_reached` | boolean | `true` when `result_count` equals `result_limit`. |
| `pagination.has_more` | boolean | Whether another batch exists. |
| `pagination.next_cursor` | string or null | Token to request the next batch; `null` at the end. |
| `meta` | object | Informational search metadata. |
| `meta.ranking_method` | string or null | `hybrid` (default since `retrieval_policy_v2`), `specter2`, or `bm25`; `null` if no candidate retrieval ran. |
| `meta.ranking_policy_version` | string | Version of the backend's ranking configuration. `retrieval_policy_v2`: hybrid ranking (rank fusion of SPECTER2 and BM25), no citation-count or graph signals. |
| `meta.dataset_version` | string | Dataset used for this search. |
| `meta.index_versions` | object | Index versions used. |
| `meta.index_versions.bm25` | string or null | Used BM25 index version, or `null`. |
| `meta.index_versions.specter2` | string or null | Used vector index version, or `null`. |
| `meta.elapsed_ms` | number | Backend processing time for this request, in milliseconds. |
| `meta.expires_at` | string | Search expiry as a UTC timestamp. |
| `meta.query_truncated` | boolean | Whether query encoding shortened the submitted text. |
| `empty_reason` | string or null | `doi_not_in_corpus`, `no_relevant_papers`, or `null` when results exist. |

An unmatched DOI returns `201` with `results: []`, both counts `0`, `has_more: false`, `next_cursor: null`, and `empty_reason: "doi_not_in_corpus"`.

### Paper-card fields: `results[]`

| Field | Type | Values / meaning |
|---|---|---|
| `paper_id` | string | Internal paper identifier. Used automatically for details/download requests. |
| `rank` | integer | Position in the whole search, starting at `1`; continues across batches. |
| `match_type` | string | `exact`: matched paper; `related`: related to the seed paper; `retrieved`: relevant to query text. |
| `title` | string | Title displayed on the card. |
| `authors` | string[] | First three stored author names; `[]` if unknown. |
| `author_count` | integer | Total stored authors; use “et al.” if greater than `authors.length`. |
| `year` | integer or null | Publication year. |
| `venue` | string or null | Journal, conference, or repository name. |
| `doi` | string or null | DOI without a URL prefix. |
| `abstract_snippet` | string | Short abstract preview, at most 300 characters; `""` if unavailable. |
| `has_abstract` | boolean | Whether a usable abstract exists. |
| `is_open_access` | boolean | Whether metadata marks the paper as open access. |
| `metrics` | object or null | Search-specific scores; `null` for exact matches. |
| `metrics.semantic_similarity` | number or null | Cosine similarity from `-1` to `1`, when computed. |
| `metrics.keyword_score` | number or null | Positive BM25 score, when computed. |
| `metrics.reference` | string | `seed_paper` or `query_text`: what the scores compare against. |
| `links` | object | Paper navigation links. |
| `links.details` | string | Relative URL for paper details. |
| `links.publication` | string or null | External publication page. |
| `links.open_access` | string or null | External freely readable page or document. |
| `download` | object | Download-button state. |
| `download.available` | boolean | Whether a PDF source is known. |
| `download.url` | string or null | Relative API download URL when available. |
| `download.reason` | string or null | `no_open_access_pdf` when unavailable; otherwise `null`. |

When `metrics` is nonnull, all three child keys are present. With hybrid ranking a card can have both scores, or only one when the paper came from one method's list. Scores are not confidence percentages; display them with their metric names. Follow the server's rank order: in hybrid ranking it comes from fusing the two methods' ranks, not from either score alone.

**Card display:** rank, title, authors, year, venue, abstract preview, optional metric, and Details / Read paper / Download PDF actions. Show an Exact match badge for `match_type: "exact"`. Read paper prefers `links.open_access`, then `links.publication`. Enable Download PDF only when `download.available` is true.

## 2. Load more results

**`GET /api/v1/searches/{search_id}/results?cursor={cursor}`**

### Request

```http
GET /api/v1/searches/s_example_001/results?cursor=cursor_example_next
```

| Parameter | Location | Type | Meaning |
|---|---|---|---|
| `search_id` | Path | string, required | ID from the initial search response. |
| `cursor` | Query | string, required | Copy `pagination.next_cursor` unchanged and URL encode it. |

No request body. The batch size stays the same as the initial request.

### Response: `200 OK`

Uses the **same complete response shape and field definitions as Start a search**. This example returns the second and final paper:

```json
{
  "request_id": "req_002",
  "search_id": "s_example_001",
  "query_info": {
    "kind": "doi",
    "exact_match_ids": ["W1000000001"],
    "seed_paper_id": "W1000000001"
  },
  "results": [
    {
      "paper_id": "W1000000002",
      "rank": 2,
      "match_type": "related",
      "title": "Scientific Document Retrieval with Semantic Representations",
      "authors": ["Jordan Lee", "Taylor Morgan"],
      "author_count": 2,
      "year": 2023,
      "venue": "Example Information Retrieval Journal",
      "doi": "10.5555/paperlens.002",
      "abstract_snippet": "Scientific document representations enable retrieval across differences in terminology.",
      "has_abstract": true,
      "is_open_access": true,
      "metrics": {
        "semantic_similarity": 0.84,
        "keyword_score": null,
        "reference": "seed_paper"
      },
      "links": {
        "details": "/api/v1/papers/W1000000002",
        "publication": "https://publisher.example/papers/002",
        "open_access": "https://repository.example/papers/002"
      },
      "download": {
        "available": true,
        "url": "/api/v1/papers/W1000000002/download",
        "reason": null
      }
    }
  ],
  "pagination": {
    "page_size": 1,
    "returned_count": 1,
    "result_count": 2,
    "result_limit": 100,
    "limit_reached": false,
    "has_more": false,
    "next_cursor": null
  },
  "meta": {
    "ranking_method": "hybrid",
    "ranking_policy_version": "retrieval_policy_v2",
    "dataset_version": "openalex_nlp_v1",
    "index_versions": {
      "bm25": "bm25_v1",
      "specter2": "specter2_index_v1"
    },
    "elapsed_ms": 1.3,
    "expires_at": "2026-10-14T19:30:00Z",
    "query_truncated": false
  },
  "empty_reason": null
}
```

Append `results` to the current list. Stop when `has_more` is false. Results stay in the same order; replaying a cursor returns the same batch. Searches expire after **30 minutes**. On `404 search_not_found` or `410 search_expired`, start a new search.

`result_count` describes the retained recommendations, not every potentially relevant paper in the corpus.

## 3. Get paper details

**`GET /api/v1/papers/{paper_id}`** — called when a card is opened.

### Request

```http
GET /api/v1/papers/W1000000001
```

`paper_id` is the string from the selected card. No request body or query parameters.

### Response: `200 OK`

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
    "abstract": "We investigate how textual and citation relationships support scientific paper discovery. Our approach combines document representations with relationships between scholarly publications.",
    "has_abstract": true,
    "primary_topic": "Natural Language Processing Techniques",
    "is_open_access": true,
    "citation_counts": {
      "global_citations": 124,
      "references": 32,
      "in_corpus_references": 18,
      "in_corpus_citations": 56
    },
    "links": {
      "publication": "https://publisher.example/papers/001",
      "open_access": "https://repository.example/papers/001"
    },
    "download": {
      "available": true,
      "url": "/api/v1/papers/W1000000001/download",
      "reason": null
    }
  },
  "meta": {
    "dataset_version": "openalex_nlp_v1"
  }
}
```

### Response fields

| Field | Type | Values / meaning |
|---|---|---|
| `request_id` | string | Identifies this HTTP request. |
| `paper` | object | Complete paper metadata below. |
| `paper.paper_id` | string | Internal paper identifier. |
| `paper.doi` | string or null | DOI. |
| `paper.title` | string | Full title. |
| `paper.authors` | string[] | All stored authors, rather than the card's first three. |
| `paper.year` | integer or null | Publication year. |
| `paper.publication_date` | string or null | Date in `YYYY-MM-DD` format. |
| `paper.publication_type` | string or null | Such as `article`, `conference-paper`, or `preprint`. |
| `paper.venue` | string or null | Journal, conference, or repository. |
| `paper.abstract` | string | Full stored abstract; `""` if unavailable. |
| `paper.has_abstract` | boolean | Whether the abstract is available. |
| `paper.primary_topic` | string or null | Recorded primary topic. |
| `paper.is_open_access` | boolean | Recorded open-access status. |
| `paper.citation_counts` | object | Counts from the dataset snapshot. |
| `paper.citation_counts.global_citations` | integer | Global OpenAlex citation count captured during ingestion. |
| `paper.citation_counts.references` | integer | Outgoing references, including papers outside this corpus. |
| `paper.citation_counts.in_corpus_references` | integer | Outgoing references to papers inside this corpus. |
| `paper.citation_counts.in_corpus_citations` | integer | Incoming citations from papers inside this corpus. |
| `paper.links` | object | External reading links. |
| `paper.links.publication` | string or null | Publication-page URL. |
| `paper.links.open_access` | string or null | Freely readable page/document URL. |
| `paper.download` | object | Same download fields as a card. |
| `paper.download.available` | boolean | Whether a PDF source is known. |
| `paper.download.url` | string or null | API download URL when available. |
| `paper.download.reason` | string or null | `no_open_access_pdf` or `null`. |
| `meta` | object | Response metadata. |
| `meta.dataset_version` | string | Dataset supplying these details. |

The details view shows the full abstract, complete authors, DOI, publication information, citation counts, and reading/download actions. Rank and similarity belong to the selected search card and are not repeated in this response.

## 4. Download PDF

**`GET /api/v1/papers/{paper_id}/download`** — used by the Download PDF button.

### Request

```http
GET /api/v1/papers/W1000000001/download
```

`paper_id` comes from the card or details response. No request body or query parameters.

### Response: `200 OK`

```http
Content-Type: application/pdf
Content-Disposition: attachment; filename="paper.pdf"
X-Request-ID: req_004
```

**Body:** PDF file bytes, not JSON.

| Header | Meaning |
|---|---|
| `Content-Type` | Identifies the response as a PDF. |
| `Content-Disposition` | Requests a download and supplies a filename. The filename may vary. |
| `X-Request-ID` | Identifier for this request. |

If unavailable, return `409` with the shared error format and code `pdf_unavailable`. A known PDF source can also fail with `502` or time out with `504`.

Enable the button only when `download.available` is true. Open access alone does not guarantee a downloadable PDF.

## 5. Check readiness

**`GET /health`** — called when the app opens.

### Request

```http
GET /health
```

No parameters or request body.

### Response: `200 OK` when ready

```json
{
  "request_id": "req_005",
  "status": "ready",
  "service": "paperlens-api",
  "checks": {
    "dataset": "ready",
    "bm25_index": "ready",
    "specter2_index": "ready",
    "query_encoder": "ready",
    "search_store": "ready"
  },
  "dataset_version": "openalex_nlp_v1",
  "num_papers": 19082
}
```

| Field | Type | Values / meaning |
|---|---|---|
| `request_id` | string | Identifies this HTTP request. |
| `status` | string | `ready` or `not_ready`. |
| `service` | string | Service name: `paperlens-api`. |
| `checks` | object | Component readiness values below. |
| `checks.dataset` | string | Paper collection state. |
| `checks.bm25_index` | string | Keyword index state. |
| `checks.specter2_index` | string | Vector index state. |
| `checks.query_encoder` | string | Query-encoding model state. |
| `checks.search_store` | string | Search-result storage state. |
| `dataset_version` | string or null | Loaded dataset version; `null` before loading. |
| `num_papers` | integer or null | Loaded paper count; `null` before loading. |

Each `checks` value is `ready`, `loading`, `unavailable`, or `failed`. If any required check is not ready, return **`503`** with the same response shape and `status: "not_ready"`. The frontend displays a preparing/unavailable state and retries.

## Shared errors

All endpoint errors use this JSON shape, except the readiness `503` described above:

```json
{
  "request_id": "req_006",
  "error": {
    "code": "invalid_page_size",
    "message": "page_size must be an integer between 1 and 50.",
    "field": "page_size",
    "retryable": false
  }
}
```

| Field | Type | Meaning |
|---|---|---|
| `request_id` | string | Request identifier for debugging. |
| `error` | object | Failure information. |
| `error.code` | string | Machine-readable error code. |
| `error.message` | string | Message the frontend can display. |
| `error.field` | string or null | Invalid field name; `null` for a general failure. |
| `error.retryable` | boolean | Whether retrying the same request later may help. |

| HTTP status | Common codes | Meaning / action |
|---|---|---|
| `400` | `invalid_json` | Correct the JSON request. |
| `404` | `paper_not_found`, `search_not_found`, `route_not_found` | Resource unavailable; start a new search for an unavailable search ID. |
| `405` | `method_not_allowed` | Use the endpoint's documented HTTP method. |
| `409` | `pdf_unavailable` | No downloadable PDF; keep Read paper available if a link exists. |
| `410` | `search_expired` | Start a new search. |
| `413` | `request_too_large` | Reduce the request body. |
| `415` | `unsupported_media_type` | Send `Content-Type: application/json`. |
| `422` | `invalid_query`, `query_too_long`, `invalid_doi`, `invalid_page_size`, `unknown_field`, `invalid_parameter`, `invalid_cursor`, `cursor_search_mismatch` | Correct the indicated field or parameter. |
| `500` | `internal_error` | Server failure. |
| `502` | `pdf_upstream_error` | PDF provider failed. |
| `503` | `service_not_ready`, `search_capacity_exceeded` | Temporarily unavailable; retry later. |
| `504` | `pdf_timeout` | PDF provider timed out; retry later. |
