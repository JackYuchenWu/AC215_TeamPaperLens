"""Every endpoint, field and error code in api_communications.md."""

from __future__ import annotations

import pytest

from conftest import make_client

CARD_KEYS = ["paper_id", "rank", "match_type", "title", "authors", "author_count", "year", "venue", "doi",
             "abstract_snippet", "has_abstract", "is_open_access", "metrics", "links", "download"]
SEARCH_KEYS = ["request_id", "search_id", "query_info", "results", "pagination", "meta", "empty_reason"]


def search(client, query, page_size=None, **extra):
    body = {"query": query, **({"page_size": page_size} if page_size else {}), **extra}
    return client.post("/api/v1/searches", json=body)


def assert_error(resp, status, code, field=None):
    assert resp.status_code == status, resp.text
    body = resp.json()
    assert list(body) == ["request_id", "error"]
    assert body["error"]["code"] == code
    assert body["error"]["field"] == field
    assert set(body["error"]) == {"code", "message", "field", "retryable"}
    assert resp.headers["X-Request-ID"] == body["request_id"]


# ---------------------------------------------------------------- health
def test_health_ready(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ready" and body["service"] == "paperlens-api"
    assert set(body["checks"]) == {"dataset", "bm25_index", "specter2_index", "query_encoder", "search_store"}
    assert body["dataset_version"] == "openalex_nlp_test" and body["num_papers"] == 29


def test_health_and_search_while_loading(backend, clock):
    with make_client(backend, clock, ready=False) as c:
        r = c.get("/health")
        assert r.status_code == 503 and r.json()["status"] == "not_ready"
        assert r.json()["checks"]["dataset"] == "loading" and r.json()["dataset_version"] is None
        resp = search(c, "attention")
        assert_error(resp, 503, "service_not_ready")
        assert resp.json()["error"]["retryable"] is True


# ---------------------------------------------------------------- search kinds
def test_doi_search_exact_then_related(client, backend):
    r = search(client, "https://doi.org/10.5555/ATTENTION", page_size=3)
    assert r.status_code == 201
    body = r.json()
    assert list(body) == SEARCH_KEYS
    assert body["query_info"] == {"kind": "doi", "exact_match_ids": ["W1"], "seed_paper_id": "W1"}
    first, second = body["results"][0], body["results"][1]
    assert list(first) == CARD_KEYS
    assert first["match_type"] == "exact" and first["metrics"] is None and first["rank"] == 1
    assert second["match_type"] == "related" and second["rank"] == 2
    # default policy v2 = hybrid: both component scores when the paper was in both lists
    assert second["metrics"] == {"semantic_similarity": 0.9, "keyword_score": 12.0, "reference": "seed_paper"}
    assert body["meta"]["ranking_method"] == "hybrid"
    assert body["meta"]["index_versions"] == {"bm25": "bm25_v1", "specter2": "specter2_index_v1"}
    assert body["meta"]["ranking_policy_version"] == "retrieval_policy_v2"
    assert body["meta"]["expires_at"].endswith("Z") and body["empty_reason"] is None
    assert backend.calls[0][:3] == ("related", "W1", 99)  # 100 retained in total, exact match included
    assert body["pagination"]["result_count"] == 29 and body["pagination"]["limit_reached"] is False


def test_card_fields(client):
    card = search(client, "10.5555/attention").json()["results"][0]
    assert card["authors"] == ["Author 0", "Author 1", "Author 2"] and card["author_count"] == 5
    assert card["links"] == {"details": "/api/v1/papers/W1", "publication": "https://doi.org/10.5555/attention",
                             "open_access": "https://arxiv.org/pdf/1706.03762"}
    assert card["download"] == {"available": True, "url": "/api/v1/papers/W1/download", "reason": None}
    assert len(card["abstract_snippet"]) <= 300 and card["is_open_access"] is True


def test_unknown_doi_is_empty_201(client):
    r = search(client, "doi:10.9999/not-here")
    assert r.status_code == 201
    body = r.json()
    assert body["results"] == [] and body["empty_reason"] == "doi_not_in_corpus"
    assert body["query_info"] == {"kind": "doi", "exact_match_ids": [], "seed_paper_id": None}
    p = body["pagination"]
    assert (p["returned_count"], p["result_count"], p["has_more"], p["next_cursor"]) == (0, 0, False, None)
    assert body["meta"]["ranking_method"] is None
    assert body["meta"]["index_versions"] == {"bm25": None, "specter2": None}


def test_exact_title_unique_uses_seed(client):
    body = search(client, "  bert: PRE-TRAINING of deep bidirectional transformers ").json()
    assert body["query_info"] == {"kind": "exact_title", "exact_match_ids": ["W2"], "seed_paper_id": "W2"}
    assert body["results"][1]["metrics"]["reference"] == "seed_paper"


def test_exact_title_ambiguous_falls_back_to_text(client, backend):
    body = search(client, "Neural CRF Parsing").json()
    assert body["query_info"] == {"kind": "exact_title", "exact_match_ids": ["W3", "W4"], "seed_paper_id": None}
    assert [r["match_type"] for r in body["results"][:3]] == ["exact", "exact", "retrieved"]
    assert body["results"][2]["metrics"]["reference"] == "query_text"
    assert backend.calls[-1] == ("text", "Neural CRF Parsing", 98, ("W3", "W4"))


def test_free_text(client):
    body = search(client, "retrieval augmented generation for science").json()
    assert body["query_info"] == {"kind": "text", "exact_match_ids": [], "seed_paper_id": None}
    assert all(r["match_type"] == "retrieved" for r in body["results"])
    assert body["meta"]["query_truncated"] is False


def test_long_text_reports_truncation(client):
    assert search(client, "word " * 1000).json()["meta"]["query_truncated"] is True


def test_no_relevant_papers(client):
    body = search(client, "zzz nothing matches").json()
    assert body["results"] == [] and body["empty_reason"] == "no_relevant_papers"


def test_hybrid_keeps_partial_component_scores(client):
    results = client.post("/api/v1/searches", json={"query": "free text", "page_size": 3}).json()["results"]
    assert [r["metrics"]["keyword_score"] for r in results] == [12.0, 11.5, None]   # 3rd: only in SPECTER2 list
    assert all(r["metrics"]["semantic_similarity"] is not None for r in results)


def test_specter2_policy_fills_semantic_only(backend, clock):
    with make_client(backend, clock, ranking_method="specter2") as c:
        body = c.post("/api/v1/searches", json={"query": "some free text"}).json()
    assert body["meta"]["ranking_method"] == "specter2"
    assert body["meta"]["index_versions"] == {"bm25": None, "specter2": "specter2_index_v1"}
    assert body["results"][0]["metrics"] == {"semantic_similarity": 0.9, "keyword_score": None, "reference": "query_text"}


def test_bm25_policy_fills_keyword_score(backend, clock):
    with make_client(backend, clock, ranking_method="bm25") as c:
        body = search(c, "some free text").json()
    assert body["meta"]["ranking_method"] == "bm25"
    assert body["meta"]["index_versions"] == {"bm25": "bm25_v1", "specter2": None}
    assert body["results"][0]["metrics"]["keyword_score"] == 12.0
    assert body["results"][0]["metrics"]["semantic_similarity"] is None


def test_paper_without_pdf_or_abstract(client):
    card = search(client, "A paper without an abstract").json()["results"][0]
    assert card["abstract_snippet"] == "" and card["has_abstract"] is False
    assert card["download"] == {"available": False, "url": None, "reason": "no_open_access_pdf"}


# ---------------------------------------------------------------- pagination
def test_pagination_walks_all_results_and_replays(client):
    first = search(client, "some text", page_size=10).json()
    sid, seen, cursor = first["search_id"], [r["rank"] for r in first["results"]], first["pagination"]["next_cursor"]
    pages = []
    while cursor:
        r = client.get(f"/api/v1/searches/{sid}/results", params={"cursor": cursor})
        assert r.status_code == 200
        pages.append((cursor, r.json()))
        seen += [x["rank"] for x in r.json()["results"]]
        cursor = r.json()["pagination"]["next_cursor"]
    assert seen == list(range(1, 30))
    last = pages[-1][1]
    assert last["pagination"]["has_more"] is False and last["pagination"]["next_cursor"] is None
    assert list(last) == SEARCH_KEYS and last["query_info"] == first["query_info"]
    # replaying a cursor returns the same batch
    again = client.get(f"/api/v1/searches/{sid}/results", params={"cursor": pages[0][0]}).json()
    assert again["results"] == pages[0][1]["results"] and again["request_id"] != pages[0][1]["request_id"]


def test_cursor_errors(client):
    a = search(client, "first search", page_size=5).json()
    b = search(client, "second search", page_size=5).json()
    url = f"/api/v1/searches/{a['search_id']}/results"
    assert_error(client.get(url), 422, "invalid_parameter", "cursor")
    assert_error(client.get(url, params={"cursor": "garbage!"}), 422, "invalid_cursor", "cursor")
    assert_error(client.get(url, params={"cursor": b["pagination"]["next_cursor"]}), 422,
                 "cursor_search_mismatch", "cursor")
    assert_error(client.get(url, params={"cursor": a["pagination"]["next_cursor"], "x": "1"}), 422,
                 "unknown_field", "x")


def test_search_not_found_and_expired(client, clock):
    s = search(client, "text", page_size=5).json()
    from paperlens_api.store import encode_cursor
    ghost = "s_ffffffff_000000000000"
    assert_error(client.get(f"/api/v1/searches/{ghost}/results", params={"cursor": encode_cursor(ghost, 5)}),
                 404, "search_not_found")
    clock.now += 30 * 60 + 1
    r = client.get(f"/api/v1/searches/{s['search_id']}/results", params={"cursor": s["pagination"]["next_cursor"]})
    assert_error(r, 410, "search_expired")


def test_store_capacity(backend, clock):
    with make_client(backend, clock, store_capacity=2) as c:
        search(c, "one"), search(c, "two")
        assert_error(search(c, "three"), 503, "search_capacity_exceeded")
        clock.now += 30 * 60 + 1  # expired searches free their slots
        assert search(c, "four").status_code == 201


# ---------------------------------------------------------------- request validation
@pytest.mark.parametrize("body,status,code,field", [
    ({"page_size": 5}, 422, "invalid_query", "query"),
    ({"query": "   "}, 422, "invalid_query", "query"),
    ({"query": 5}, 422, "invalid_query", "query"),
    ({"query": "x" * 20_001}, 422, "query_too_long", "query"),
    ({"query": "ok", "page_size": 0}, 422, "invalid_page_size", "page_size"),
    ({"query": "ok", "page_size": 51}, 422, "invalid_page_size", "page_size"),
    ({"query": "ok", "page_size": "20"}, 422, "invalid_page_size", "page_size"),
    ({"query": "ok", "page_size": True}, 422, "invalid_page_size", "page_size"),
    ({"query": "ok", "method": "bm25"}, 422, "unknown_field", "method"),
    ({"query": "doi:not-a-doi"}, 422, "invalid_doi", "query"),
    ({"query": "10.1234"}, 422, "invalid_doi", "query"),
])
def test_search_validation(client, body, status, code, field):
    assert_error(client.post("/api/v1/searches", json=body), status, code, field)


def test_bad_json_media_type_and_size(client):
    assert_error(client.post("/api/v1/searches", content=b"{nope", headers={"Content-Type": "application/json"}),
                 400, "invalid_json")
    assert_error(client.post("/api/v1/searches", content=b"[1]", headers={"Content-Type": "application/json"}),
                 400, "invalid_json")
    assert_error(client.post("/api/v1/searches", content=b"query=x", headers={"Content-Type": "text/plain"}),
                 415, "unsupported_media_type")
    big = b'{"query": "' + b"x" * 1_000_001 + b'"}'
    assert_error(client.post("/api/v1/searches", content=big, headers={"Content-Type": "application/json"}),
                 413, "request_too_large")


def test_route_and_method_errors(client):
    assert_error(client.get("/api/v1/nothing"), 404, "route_not_found")
    assert_error(client.get("/api/v1/searches"), 405, "method_not_allowed")


# ---------------------------------------------------------------- details + download
def test_paper_details(client):
    r = client.get("/api/v1/papers/W1")
    assert r.status_code == 200
    p = r.json()["paper"]
    assert list(r.json()) == ["request_id", "paper", "meta"] and r.json()["meta"] == {"dataset_version": "openalex_nlp_test"}
    assert len(p["authors"]) == 5 and p["publication_type"] == "conference-paper"
    assert p["citation_counts"] == {"global_citations": 10, "references": 30, "in_corpus_references": 12,
                                    "in_corpus_citations": 4}
    assert p["links"] == {"publication": "https://doi.org/10.5555/attention",
                          "open_access": "https://arxiv.org/pdf/1706.03762"}
    assert_error(client.get("/api/v1/papers/W999"), 404, "paper_not_found")


def test_download(client):
    r = client.get("/api/v1/papers/W1/download")
    assert r.status_code == 200 and r.content.startswith(b"%PDF")
    assert r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"] == 'attachment; filename="W1.pdf"'
    assert r.headers["X-Request-ID"].startswith("req_")
    assert_error(client.get("/api/v1/papers/W5/download"), 409, "pdf_unavailable")       # no PDF source
    assert_error(client.get("/api/v1/papers/W2/download"), 504, "pdf_timeout")           # ACL DOI -> slow
    assert_error(client.get("/api/v1/papers/W999/download"), 404, "paper_not_found")


def test_download_non_pdf_is_502(backend, clock):
    from conftest import PAPERS
    PAPERS["W5"]["oa_url"] = "https://example.org/paper.pdf"  # looks like a PDF, serves HTML
    try:
        with make_client(backend, clock) as c:
            assert_error(c.get("/api/v1/papers/W5/download"), 502, "pdf_upstream_error")
    finally:
        PAPERS["W5"]["oa_url"] = "https://example.org/landing"


def test_cors_exposes_request_id(client):
    r = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert r.headers["access-control-allow-origin"] == "*"
    assert "X-Request-ID" in r.headers["access-control-expose-headers"]
