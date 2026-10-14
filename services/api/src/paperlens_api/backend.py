"""What the API needs from the retrieval core, and loading it in the background.

`Backend` is the narrow interface the endpoints use. `RetrieverBackend` implements it on top of
`paperlens_retrieval`; tests implement it with a few in-memory papers, so the full HTTP contract
can be tested without loading SPECTER2.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Collection
from typing import Protocol

log = logging.getLogger("paperlens_api")

CHECKS = ("dataset", "bm25_index", "specter2_index", "query_encoder", "search_store")


class Backend(Protocol):
    dataset_version: str
    num_papers: int

    def get(self, paper_id: str) -> dict | None: ...
    def find_by_doi(self, doi: str) -> list[str]: ...
    def find_by_title(self, title: str) -> list[str]: ...
    def related(self, paper_id: str, method: str, k: int, exclude: Collection[str]) -> list[tuple[str, float]]: ...
    def text_search(self, query: str, method: str, k: int, exclude: Collection[str]) -> list[tuple[str, float]]: ...
    def query_truncated(self, query: str, method: str) -> bool: ...
    def index_version(self, method: str) -> str: ...


class RetrieverBackend:
    """Backend over the real BM25 + SPECTER2 indexes."""

    def __init__(self, retriever):
        self.r = retriever
        self.dataset_version = retriever.corpus.dataset_version
        self.num_papers = len(retriever.corpus)
        # build the DOI / title lookup tables now, not on the first user's query (~200 ms)
        retriever.corpus.find_by_doi("")
        retriever.corpus.find_by_title("warm-up")

    def get(self, paper_id):
        return self.r.corpus.get(paper_id)

    def find_by_doi(self, doi):
        return self.r.corpus.find_by_doi(doi)

    def find_by_title(self, title):
        return self.r.corpus.find_by_title(title)

    def related(self, paper_id, method, k, exclude):
        return [(x["paper_id"], x["score"]) for x in self.r.search_by_paper(paper_id, method, k, exclude)]

    def text_search(self, query, method, k, exclude):
        index = self.r.bm25 if method == "bm25" else self.r.specter2
        return [(x["paper_id"], x["score"]) for x in index.search(query, k, set(exclude))]

    def query_truncated(self, query, method):
        return method == "specter2" and self.r.specter2.encoder.is_truncated(query)

    def index_version(self, method):
        index = self.r.bm25 if method == "bm25" else self.r.specter2
        return index.manifest["index_version"]


class ServiceState:
    """Readiness of each component, as reported by GET /health."""

    def __init__(self):
        self.checks = {c: "loading" for c in CHECKS}
        self.checks["search_store"] = "ready"  # in-memory, nothing to load
        self.backend: Backend | None = None
        self.failed = False
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self.backend is not None and all(v == "ready" for v in self.checks.values())

    def set(self, check: str, value: str) -> None:
        with self._lock:
            self.checks[check] = value

    def fail(self, current: str, exc: BaseException) -> None:
        log.exception("startup failed while loading %s: %s", current, exc)
        with self._lock:
            self.failed = True
            self.checks[current] = "failed"
            for c, v in self.checks.items():
                if v == "loading":
                    self.checks[c] = "unavailable"

    def load_retrieval(self, device: str) -> None:
        """Load corpus -> BM25 -> SPECTER2 one by one so /health can show progress."""
        from paperlens_retrieval.bm25 import BM25Index
        from paperlens_retrieval.config import Paths
        from paperlens_retrieval.corpus import Corpus
        from paperlens_retrieval.retriever import PaperLensRetriever
        from paperlens_retrieval.specter2 import Specter2Index

        current = "dataset"
        try:
            paths = Paths()
            corpus = Corpus.load(paths)
            self.set("dataset", "ready")
            current = "bm25_index"
            bm25 = BM25Index(corpus, paths.bm25_dir)
            self.set("bm25_index", "ready")
            current = "specter2_index"
            specter2 = Specter2Index(corpus, paths.specter2_dir, device)  # index + encoder + warm-up
            self.set("specter2_index", "ready")
            self.set("query_encoder", "ready")
            self.backend = RetrieverBackend(PaperLensRetriever.from_components(paths, corpus, bm25, specter2))
            log.info("ready: %s, %d papers, SPECTER2 on %s", corpus.dataset_version, len(corpus),
                     specter2.encoder.device)
        except BaseException as exc:  # noqa: BLE001 -- reported via /health, never crashes the server
            self.fail(current, exc)
