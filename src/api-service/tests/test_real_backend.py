"""The API on the real corpus and indexes. Skipped unless data/, artifacts/ and models/ exist
(run the pipeline once); loads SPECTER2 on CPU, so it takes ~10 s."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[3]
NEEDED = [REPO / "data/processed/openalex_nlp_v1/papers.parquet", REPO / "artifacts/specter2_index_v1/embeddings.npy",
          REPO / "models"]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="real data/indexes not built locally")


@pytest.fixture(scope="module")
def client():
    os.environ.setdefault("PAPERLENS_DATA_DIR", str(REPO / "data"))
    os.environ.setdefault("PAPERLENS_ARTIFACTS_DIR", str(REPO / "artifacts"))
    os.environ.setdefault("PAPERLENS_MODEL_DIR", str(REPO / "models"))
    from paperlens_api.backend import ServiceState
    from paperlens_api.config import ApiSettings
    from paperlens_api.main import create_app

    app = create_app(ApiSettings(log_to_file=False, device="cpu", ranking_method="hybrid"),
                     load_backend=lambda state: ServiceState.load_retrieval(state, "cpu"))
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ready"
        yield c


def test_doi_search_on_real_corpus(client):
    body = client.post("/api/v1/searches", json={"query": "https://doi.org/10.48550/arXiv.2312.07559",
                                                 "page_size": 20}).json()
    assert body["query_info"]["exact_match_ids"] == ["W4389761608"]  # PaperQA
    assert body["pagination"]["result_count"] == 100 and body["pagination"]["limit_reached"] is True
    related = body["results"][1:]
    assert all(r["match_type"] == "related" for r in related)
    assert [r["rank"] for r in body["results"]] == list(range(1, 21))
    # hybrid (retrieval_policy_v2) fuses ranks, so similarity is not monotone; most top hits are in both lists
    assert body["meta"]["ranking_method"] == "hybrid"
    assert all(body["meta"]["index_versions"].values())
    assert all(r["metrics"]["semantic_similarity"] is not None or r["metrics"]["keyword_score"] is not None
               for r in related)
    assert sum(r["metrics"]["semantic_similarity"] is not None for r in related) >= len(related) // 2


def test_exact_title_and_text(client):
    t = client.post("/api/v1/searches", json={"query": "attention is all you need"}).json()
    assert t["query_info"]["kind"] == "exact_title" and t["query_info"]["seed_paper_id"] is not None
    x = client.post("/api/v1/searches", json={"query": "hallucination in large language models"}).json()
    assert x["query_info"]["kind"] == "text" and len(x["results"]) == 20
    assert "allucination" in x["results"][0]["title"]


def test_details_have_real_counts(client):
    p = client.get("/api/v1/papers/W4389761608").json()["paper"]
    assert p["doi"] == "10.48550/arxiv.2312.07559" and p["publication_type"] == "preprint"
    assert p["citation_counts"]["global_citations"] > 0
