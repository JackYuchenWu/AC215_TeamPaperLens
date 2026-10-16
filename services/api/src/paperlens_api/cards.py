"""Build the JSON shapes defined in api_communications.md from corpus records."""

from __future__ import annotations

import re
from datetime import datetime, timezone

from .config import RANKING_POLICY_VERSION, ApiSettings
from .store import Hit, StoredSearch, encode_cursor

SNIPPET_CHARS = 300
CARD_AUTHORS = 3

# Dataset v2 stores an explicit PDF URL (OpenAlex best_oa_location.pdf_url); it is used first.
# For v1 (and v2 papers without one) a PDF source is "known" when the open-access link is a PDF
# endpoint, or the DOI is an ACL Anthology DOI (10.18653/v1/<id> -> https://aclanthology.org/<id>.pdf).
# The download endpoint still checks the bytes really are a PDF.
_PDF_URL_RE = re.compile(r"\.pdf(?:$|[?#])|/pdf(?:/|$|[?#])|arxiv\.org/pdf/|/download/", re.IGNORECASE)
_ACL_DOI_RE = re.compile(r"^10\.18653/v1/(.+)$", re.IGNORECASE)
_OLD_ACL_ID_RE = re.compile(r"^[a-z]\d{2}-\d{4}$", re.IGNORECASE)


def pdf_source(paper: dict) -> str | None:
    explicit = paper.get("pdf_url")
    if explicit and explicit.startswith(("http://", "https://")):
        return explicit
    oa = paper.get("oa_url")
    if oa and oa.startswith(("http://", "https://")) and _PDF_URL_RE.search(oa):
        return oa
    doi = paper.get("doi")
    if doi and (m := _ACL_DOI_RE.match(doi)):
        acl_id = m.group(1)
        acl_id = acl_id.upper() if _OLD_ACL_ID_RE.match(acl_id) else acl_id  # D15-1200 vs 2020.acl-main.1
        return f"https://aclanthology.org/{acl_id}.pdf"
    return None


def snippet(abstract: str) -> str:
    if len(abstract) <= SNIPPET_CHARS:
        return abstract
    return abstract[: SNIPPET_CHARS - 3].rsplit(" ", 1)[0].rstrip(" ,;:") + "..."


def download_info(paper: dict) -> dict:
    if pdf_source(paper):
        return {"available": True, "url": f"/api/v1/papers/{paper['paper_id']}/download", "reason": None}
    return {"available": False, "url": None, "reason": "no_open_access_pdf"}


def links(paper: dict) -> dict:
    return {"publication": paper.get("url"), "open_access": paper.get("oa_url")}


def card(paper: dict, rank: int, hit: Hit) -> dict:
    metrics = None
    if hit.match_type != "exact":
        metrics = {"semantic_similarity": hit.semantic_similarity, "keyword_score": hit.keyword_score,
                   "reference": hit.reference}
    authors = paper.get("authors") or []
    return {
        "paper_id": paper["paper_id"],
        "rank": rank,
        "match_type": hit.match_type,
        "title": paper["title"],
        "authors": authors[:CARD_AUTHORS],
        "author_count": len(authors),
        "year": paper.get("year"),
        "venue": paper.get("venue"),
        "doi": paper.get("doi"),
        "abstract_snippet": snippet(paper.get("abstract") or ""),
        "has_abstract": bool(paper.get("has_abstract")),
        "is_open_access": bool(paper.get("is_oa")),
        "metrics": metrics,
        "links": {"details": f"/api/v1/papers/{paper['paper_id']}", **links(paper)},
        "download": download_info(paper),
    }


def details(paper: dict) -> dict:
    return {
        "paper_id": paper["paper_id"],
        "doi": paper.get("doi"),
        "title": paper["title"],
        "authors": list(paper.get("authors") or []),
        "year": paper.get("year"),
        "publication_date": paper.get("publication_date"),
        "publication_type": paper.get("type"),
        "venue": paper.get("venue"),
        "abstract": paper.get("abstract") or "",
        "has_abstract": bool(paper.get("has_abstract")),
        "primary_topic": paper.get("primary_topic"),
        "is_open_access": bool(paper.get("is_oa")),
        "citation_counts": {
            "global_citations": paper.get("cited_by_count") or 0,
            "references": paper.get("n_references") or 0,
            "in_corpus_references": paper.get("n_in_corpus_references") or 0,
            "in_corpus_citations": paper.get("n_in_corpus_citations") or 0,
        },
        "links": links(paper),
        "download": download_info(paper),
    }


def iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def search_page(s: StoredSearch, offset: int, get_paper, request_id: str, elapsed_ms: float,
                settings: ApiSettings) -> dict:
    """One batch of a search, starting at `offset`; `get_paper(paper_id)` returns a corpus record."""
    batch = s.hits[offset: offset + s.page_size]
    end = offset + len(batch)
    has_more = end < len(s.hits)
    return {
        "request_id": request_id,
        "search_id": s.search_id,
        "query_info": s.query_info,
        "results": [card(get_paper(h.paper_id), offset + i + 1, h) for i, h in enumerate(batch)],
        "pagination": {
            "page_size": s.page_size,
            "returned_count": len(batch),
            "result_count": len(s.hits),
            "result_limit": settings.result_limit,
            "limit_reached": len(s.hits) == settings.result_limit,
            "has_more": has_more,
            "next_cursor": encode_cursor(s.search_id, end) if has_more else None,
        },
        "meta": {
            "ranking_method": s.ranking_method,
            "ranking_policy_version": RANKING_POLICY_VERSION,
            "dataset_version": s.dataset_version,
            "index_versions": s.index_versions,
            "elapsed_ms": round(elapsed_ms, 1),
            "expires_at": iso_utc(s.expires_at),
            "query_truncated": s.query_truncated,
        },
        "empty_reason": s.empty_reason,
    }
