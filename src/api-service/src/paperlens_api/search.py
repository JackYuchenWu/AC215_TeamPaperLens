"""Turn one search string into a ranked, retained result list (ranking policy v1)."""

from __future__ import annotations

import re

from .backend import Backend, Scored
from .config import ApiSettings
from .errors import ApiError
from .store import Hit, StoredSearch, new_search_id

_DOI_PREFIX = r"(?:https?://(?:dx\.)?doi\.org/|doi:\s*)"
_DOI_RE = re.compile(rf"^{_DOI_PREFIX}?(10\.\d{{4,9}}/\S+)$", re.IGNORECASE)
_DOI_ATTEMPT_RE = re.compile(rf"^(?:{_DOI_PREFIX}|10\.\S*$)", re.IGNORECASE)


def parse_doi(query: str) -> str | None:
    """Return the normalized DOI if the whole query is a DOI (bare, doi:, or doi.org URL).

    Raises invalid_doi when the query is clearly meant as a DOI but is malformed."""
    q = query.strip()
    if m := _DOI_RE.match(q):
        return m.group(1).rstrip(".,;").lower()
    if _DOI_ATTEMPT_RE.match(q):
        raise ApiError(422, "invalid_doi",
                       "This looks like a DOI but is not valid. A DOI looks like 10.18653/v1/N19-1423.",
                       field="query")
    return None


def run_search(backend: Backend, settings: ApiSettings, query: str, page_size: int, now: float) -> StoredSearch:
    method = settings.ranking_method
    limit = settings.result_limit
    q = query.strip()

    doi = parse_doi(q)
    if doi is not None:
        kind, exact = "doi", backend.find_by_doi(doi)
    else:
        exact = backend.find_by_title(q)
        kind = "exact_title" if exact else "text"
    exact = exact[:limit]
    seed = exact[0] if len(exact) == 1 else None

    hits = [Hit(pid, "exact") for pid in exact]
    remaining = limit - len(hits)
    ranking_method, truncated, empty_reason = None, False, None

    if kind == "doi" and not exact:
        empty_reason = "doi_not_in_corpus"
    elif remaining > 0 and seed is not None:
        # related papers: neighbours of the matched paper's own document representation
        ranking_method = method
        hits += [_hit(s, "related", "seed_paper") for s in backend.related(seed, method, remaining, exact)]
    elif remaining > 0 and kind != "doi":
        # free text, an approximate title, or a title shared by several papers
        ranking_method = method
        truncated = backend.query_truncated(q, method)
        hits += [_hit(s, "retrieved", "query_text") for s in backend.text_search(q, method, remaining, exact)]
    if not hits and empty_reason is None:
        empty_reason = "no_relevant_papers"

    return StoredSearch(
        search_id=new_search_id(now),
        created_at=now,
        expires_at=now + settings.search_ttl_seconds,
        page_size=page_size,
        query_info={"kind": kind, "exact_match_ids": exact, "seed_paper_id": seed},
        hits=hits,
        ranking_method=ranking_method,
        index_versions={m: (backend.index_version(m) if ranking_method in (m, "hybrid") else None)
                        for m in ("bm25", "specter2")},
        dataset_version=backend.dataset_version,
        query_truncated=truncated,
        empty_reason=empty_reason,
    )


def _hit(s: Scored, match_type: str, reference: str) -> Hit:
    """Hybrid hits carry whichever component scores are known (a paper may be in one list only)."""
    r4 = lambda x: None if x is None else round(x, 4)  # noqa: E731
    return Hit(s.paper_id, match_type, semantic_similarity=r4(s.semantic_similarity),
               keyword_score=r4(s.keyword_score), reference=reference)
