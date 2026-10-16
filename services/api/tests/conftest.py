"""A tiny in-memory backend + test client, so the HTTP contract is tested without loading models."""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from paperlens_api.backend import Scored
from paperlens_api.config import ApiSettings
from paperlens_api.main import create_app


def _paper(pid, title, doi=None, oa_url=None, abstract="An abstract about retrieval. " * 3, authors=5, cites=10):
    return {
        "paper_id": pid, "doi": doi, "title": title, "abstract": abstract, "has_abstract": bool(abstract),
        "year": 2021, "publication_date": "2021-06-01", "type": "conference-paper", "venue": "ACL",
        "authors": [f"Author {i}" for i in range(authors)], "primary_topic": "Natural Language Processing Techniques",
        "cited_by_count": cites, "is_oa": oa_url is not None, "oa_url": oa_url,
        "url": f"https://doi.org/{doi}" if doi else f"https://openalex.org/{pid}",
        "n_references": 30, "n_in_corpus_references": 12, "n_in_corpus_citations": 4,
    }


PAPERS = {p["paper_id"]: p for p in [
    _paper("W1", "Attention Is All You Need", doi="10.5555/attention", oa_url="https://arxiv.org/pdf/1706.03762"),
    _paper("W2", "BERT: Pre-training of Deep Bidirectional Transformers", doi="10.18653/v1/n19-1423", cites=99),
    _paper("W3", "Neural CRF Parsing", doi="10.1/crf-a", cites=7),
    _paper("W4", "Neural CRF Parsing", doi="10.1/crf-b", cites=3),
    _paper("W5", "A paper without an abstract", abstract="", oa_url="https://example.org/landing", authors=2),
    *[_paper(f"W{i}", f"Filler paper number {i}") for i in range(6, 30)],
]}


class FakeBackend:
    dataset_version = "openalex_nlp_test"
    num_papers = len(PAPERS)

    def __init__(self):
        self.calls = []

    def get(self, pid):
        return PAPERS.get(pid)

    def find_by_doi(self, doi):
        return [p["paper_id"] for p in PAPERS.values() if p["doi"] == doi]

    def find_by_title(self, title):
        norm = lambda s: "".join(ch for ch in s.lower() if ch.isalnum())  # noqa: E731
        hits = [p for p in PAPERS.values() if norm(p["title"]) == norm(title)]
        return [p["paper_id"] for p in sorted(hits, key=lambda p: -p["cited_by_count"])]

    def _ranked(self, method, k, exclude):
        ids = [pid for pid in PAPERS if pid not in exclude][:k]
        cos = lambda i: round(0.9 - 0.01 * i, 4)  # noqa: E731
        kw = lambda i: round(12.0 - 0.5 * i, 4)   # noqa: E731
        if method == "specter2":
            return [Scored(p, cos(i), None) for i, p in enumerate(ids)]
        if method == "bm25":
            return [Scored(p, None, kw(i)) for i, p in enumerate(ids)]
        # hybrid: every third paper came from the SPECTER2 list only, so it has no BM25 score
        return [Scored(p, cos(i), None if i % 3 == 2 else kw(i)) for i, p in enumerate(ids)]

    def related(self, pid, method, k, exclude):
        self.calls.append(("related", pid, k, tuple(sorted(exclude))))
        return self._ranked(method, k, {pid, *exclude})

    def text_search(self, query, method, k, exclude):
        self.calls.append(("text", query, k, tuple(sorted(exclude))))
        return [] if "zzz" in query else self._ranked(method, k, set(exclude))

    def query_truncated(self, query, method):
        return len(query) > 2000

    def index_version(self, method):
        return {"bm25": "bm25_v1", "specter2": "specter2_index_v1"}[method]


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self):
        return self.now


def pdf_transport(request: httpx.Request) -> httpx.Response:
    if "arxiv.org" in request.url.host:
        return httpx.Response(200, content=b"%PDF-1.7 fake pdf bytes", headers={"Content-Type": "application/pdf"})
    if "aclanthology.org" in request.url.host:
        raise httpx.ReadTimeout("slow", request=request)
    return httpx.Response(200, content=b"<html>login</html>", headers={"Content-Type": "text/html"})


@pytest.fixture()
def backend():
    return FakeBackend()


@pytest.fixture()
def clock():
    return Clock()


def make_client(backend, clock, ready=True, **settings):
    def load(state):
        if ready:
            for c in state.checks:
                state.checks[c] = "ready"
            state.backend = backend
    app = create_app(ApiSettings(log_to_file=False, **settings), load_backend=load,
                     http_client=httpx.Client(transport=httpx.MockTransport(pdf_transport)), clock=clock)
    return TestClient(app)


@pytest.fixture()
def client(backend, clock):
    with make_client(backend, clock) as c:
        yield c
