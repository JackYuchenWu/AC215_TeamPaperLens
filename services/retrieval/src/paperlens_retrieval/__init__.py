"""PaperLens retrieval core: BM25 + SPECTER2 search over the OpenAlex NLP corpus."""

from .retriever import PaperLensRetriever, get_paper, load, search_bm25, search_specter2, versions
from .schema import RESULT_FIELDS, SearchResult

__all__ = [
    "PaperLensRetriever",
    "RESULT_FIELDS",
    "SearchResult",
    "get_paper",
    "load",
    "search_bm25",
    "search_specter2",
    "versions",
]
__version__ = "0.1.0"
