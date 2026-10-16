"""Public interface used by the API service.

    from paperlens_retrieval import load, search_bm25, search_specter2

    load()                                   # once, at API startup (optional; lazy otherwise)
    search_bm25("retrieval augmented generation", k=5)
    search_specter2("retrieval augmented generation", k=5)

Both functions return list[SearchResult] (see schema.py) with identical keys.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Collection

from .bm25 import BM25Index
from .config import Paths
from .corpus import Corpus
from .fusion import HYBRID_WEIGHTS, rrf
from .schema import Method, SearchResult, make_result
from .specter2 import QueryMode, Specter2Index

log = logging.getLogger(__name__)

MAX_K = 100
CANDIDATES = 100  # per-method list length fed into hybrid fusion


def _check(query: str, k: int) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if not 1 <= k <= MAX_K:
        raise ValueError(f"k must be between 1 and {MAX_K}")
    return query.strip()


class PaperLensRetriever:
    def __init__(self, paths: Paths | None = None, device: str = "auto", load_specter2: bool = True):
        self.paths = paths or Paths()
        self.corpus = Corpus.load(self.paths)
        self.bm25 = BM25Index(self.corpus, self.paths.bm25_dir)
        self.specter2 = Specter2Index(self.corpus, self.paths.specter2_dir, device) if load_specter2 else None

    @classmethod
    def from_components(cls, paths: Paths, corpus: Corpus, bm25: BM25Index,
                        specter2: Specter2Index | None) -> "PaperLensRetriever":
        """Assemble from parts loaded one by one (the API does this to report per-part readiness)."""
        r = cls.__new__(cls)
        r.paths, r.corpus, r.bm25, r.specter2 = paths, corpus, bm25, specter2
        return r

    def search_bm25(self, query: str, k: int = 10, exclude_ids: Collection[str] = ()) -> list[SearchResult]:
        return self.bm25.search(_check(query, k), k, set(exclude_ids))

    def search_specter2(self, query: str, k: int = 10, exclude_ids: Collection[str] = (),
                        mode: QueryMode = "auto") -> list[SearchResult]:
        if self.specter2 is None:
            raise RuntimeError("SPECTER2 index not loaded (load_specter2=False)")
        return self.specter2.search(_check(query, k), k, set(exclude_ids), mode)

    def search_hybrid(self, query: str, k: int = 10, exclude_ids: Collection[str] = ()) -> list[SearchResult]:
        """Reciprocal rank fusion of SPECTER2 (weight 0.6) and BM25 (0.4) top-100 lists; see fusion.py."""
        query, exclude = _check(query, k), set(exclude_ids)
        lists = {"bm25": self.bm25.search(query, CANDIDATES, exclude),
                 "specter2": self.search_specter2(query, CANDIDATES, exclude)}
        return self._fuse(lists, k)

    def _fuse(self, lists: dict[str, list[SearchResult]], k: int) -> list[SearchResult]:
        fused = rrf([([x["paper_id"] for x in lists[m]], w) for m, w in HYBRID_WEIGHTS.items()])
        return [make_result(self.corpus.get(pid), score, rank, "hybrid")
                for rank, (pid, score) in enumerate(fused[:k], start=1)]

    def search(self, query: str, method: Method = "bm25", k: int = 10) -> list[SearchResult]:
        if method == "bm25":
            return self.search_bm25(query, k)
        if method == "specter2":
            return self.search_specter2(query, k)
        if method == "hybrid":
            return self.search_hybrid(query, k)
        raise ValueError(f"unknown method {method!r}; expected 'bm25', 'specter2' or 'hybrid'")

    def get_paper(self, paper_id: str) -> dict | None:
        return self.corpus.get(paper_id)

    def search_by_paper(self, paper_id: str, method: Method, k: int = 10,
                        exclude_ids: Collection[str] = ()) -> list[SearchResult]:
        """'Find papers related to this corpus paper' -- the paper itself is always excluded."""
        row = self.corpus.id_to_row.get(paper_id)
        if row is None:
            raise KeyError(paper_id)
        exclude = {paper_id, *exclude_ids}
        if method == "bm25":
            return self.bm25.search(self.corpus.papers.at[row, "text"], k, exclude)
        if method == "specter2":
            # stored document embedding == encoding the paper again with the proximity adapter
            return self.specter2.search_vector(self.specter2.embedding(paper_id), k, exclude)
        if method == "hybrid":
            n = max(k, CANDIDATES)
            return self._fuse({m: self.search_by_paper(paper_id, m, n, exclude_ids) for m in HYBRID_WEIGHTS}, k)
        raise ValueError(f"unknown method {method!r}")

    def versions(self) -> dict:
        v = {"dataset_version": self.corpus.dataset_version, "num_papers": len(self.corpus),
             "bm25_index": self.bm25.manifest["index_version"]}
        if self.specter2:
            m = self.specter2.manifest
            v |= {"specter2_index": m["index_version"], "specter2_model": m["base_model"],
                  "specter2_revisions": m["hf_revisions"], "specter2_device": self.specter2.encoder.device,
                  "vector_store": self.specter2.store.name}
        return v


# ---- module-level convenience API (one shared retriever per process) ----
_retriever: PaperLensRetriever | None = None
_lock = threading.Lock()


def load(paths: Paths | None = None, device: str = "auto", load_specter2: bool = True) -> PaperLensRetriever:
    global _retriever
    with _lock:
        if _retriever is None:
            _retriever = PaperLensRetriever(paths, device, load_specter2)
    return _retriever


def search_bm25(query: str, k: int = 10) -> list[SearchResult]:
    return load().search_bm25(query, k)


def search_specter2(query: str, k: int = 10) -> list[SearchResult]:
    return load().search_specter2(query, k)


def search_hybrid(query: str, k: int = 10) -> list[SearchResult]:
    return load().search_hybrid(query, k)


def get_paper(paper_id: str) -> dict | None:
    return load().get_paper(paper_id)


def versions() -> dict:
    return load().versions()
