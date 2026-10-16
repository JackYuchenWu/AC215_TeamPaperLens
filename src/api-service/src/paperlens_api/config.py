"""API settings, read from environment variables (all optional)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

# Bump when the ranking behaviour below changes; it is reported in every search response.
#   retrieval_policy_v1 (MS2 until 15 Oct): SPECTER2 only.
#   retrieval_policy_v2 (content-first, after the MS1 feedback):
#     - DOI / exact-title queries: exact matches first, then papers related to the matched paper
#     - ranking = hybrid: reciprocal rank fusion of SPECTER2 (weight 0.6) and BM25 (0.4) top-100 lists,
#       following Basseri, Protopapas et al. (2026). Best on long-tail NDCG@10 in experiments/content_v1
#       and bias_v1, without raising the share of famous papers. No citation-count or graph signals.
#     - each result keeps its component scores (cosine and/or BM25) for display
#     - at most 100 papers retained per search, exact matches included
#   PAPERLENS_RANKING_METHOD=specter2|bm25 still selects a single method (for comparison/debugging).
RANKING_POLICY_VERSION = "retrieval_policy_v2"
RANKING_METHODS = ("hybrid", "specter2", "bm25")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class ApiSettings:
    ranking_method: str = field(default_factory=lambda: _env("PAPERLENS_RANKING_METHOD", "hybrid"))
    device: str = field(default_factory=lambda: _env("PAPERLENS_DEVICE", "auto"))
    search_ttl_seconds: int = field(default_factory=lambda: int(_env("PAPERLENS_SEARCH_TTL_SECONDS", "1800")))
    store_capacity: int = field(default_factory=lambda: int(_env("PAPERLENS_SEARCH_STORE_CAPACITY", "10000")))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(o.strip() for o in _env("PAPERLENS_CORS_ORIGINS", "*").split(",") if o.strip()))
    pdf_timeout_seconds: float = field(default_factory=lambda: float(_env("PAPERLENS_PDF_TIMEOUT_SECONDS", "20")))
    pdf_max_bytes: int = field(default_factory=lambda: int(_env("PAPERLENS_PDF_MAX_BYTES", str(50 * 1024 * 1024))))
    log_to_file: bool = field(default_factory=lambda: _env("PAPERLENS_API_LOG_TO_FILE", "1") == "1")

    # contract constants (api_communications.md)
    result_limit: int = 100
    default_page_size: int = 20
    max_page_size: int = 50
    max_query_chars: int = 20_000
    max_body_bytes: int = 1_000_000

    def __post_init__(self):
        if self.ranking_method not in RANKING_METHODS:
            raise ValueError(f"PAPERLENS_RANKING_METHOD must be one of {RANKING_METHODS}, not {self.ranking_method!r}")
