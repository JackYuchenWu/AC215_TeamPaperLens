"""The one result format shared by every retrieval method.

search_bm25() and search_specter2() both return list[SearchResult], sorted by
rank. `score` is only comparable within one method (BM25 scores are unbounded;
SPECTER2 scores are cosine similarities in [-1, 1]).
"""

from __future__ import annotations

from typing import Literal, TypedDict

Method = Literal["bm25", "specter2", "hybrid"]

ABSTRACT_SNIPPET_CHARS = 300


class SearchResult(TypedDict):
    rank: int                   # 1-based
    paper_id: str               # OpenAlex work id, e.g. "W2963403868"
    title: str
    year: int | None
    venue: str | None
    authors: list[str]          # first 10 authors
    url: str | None             # DOI link if available, else landing page / OpenAlex
    oa_url: str | None          # open-access full text, if any
    abstract_snippet: str       # "" when the paper has no abstract
    score: float
    method: Method


RESULT_FIELDS = tuple(SearchResult.__annotations__)


def make_result(paper: dict, score: float, rank: int, method: Method) -> SearchResult:
    abstract = paper.get("abstract") or ""
    snippet = abstract if len(abstract) <= ABSTRACT_SNIPPET_CHARS else abstract[:ABSTRACT_SNIPPET_CHARS].rsplit(" ", 1)[0] + "..."
    return SearchResult(
        rank=rank,
        paper_id=paper["paper_id"],
        title=paper["title"],
        year=paper.get("year"),
        venue=paper.get("venue") or None,
        authors=list(paper.get("authors") or [])[:10],
        url=paper.get("url") or None,
        oa_url=paper.get("oa_url") or None,
        abstract_snippet=snippet,
        score=round(float(score), 6),
        method=method,
    )
