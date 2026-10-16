"""Builds a BM25 index over a tiny synthetic corpus and checks the shared result contract."""

import json

import pandas as pd
import pytest

from paperlens_retrieval.bm25 import BM25Index, build_bm25
from paperlens_retrieval.config import Paths
from paperlens_retrieval.corpus import Corpus, sha256_file
from paperlens_retrieval.schema import RESULT_FIELDS

PAPERS = [
    ("W1", "Attention is all you need", "We propose the Transformer, based solely on attention mechanisms."),
    ("W2", "BERT: pre-training of deep bidirectional transformers", "Language representation model BERT."),
    ("W3", "Neural machine translation by jointly learning to align", "Attention for translation."),
    ("W4", "A paper without an abstract about parsing", ""),
]


@pytest.fixture()
def paths(tmp_path):
    p = Paths(data_dir=tmp_path / "data", artifacts_dir=tmp_path / "artifacts", dataset_version="test_v1")
    p.processed_dir.mkdir(parents=True)
    df = pd.DataFrame([{
        "paper_id": pid, "title": t, "abstract": a, "has_abstract": bool(a),
        "text": f"{t}. {a}" if a else t, "year": 2020, "venue": None if pid == "W4" else "ACL",
        "authors": ["A. Author"], "url": f"https://openalex.org/{pid}", "oa_url": None,
        "n_in_corpus_references": 0,
    } for pid, t, a in PAPERS])
    df["year"] = df["year"].astype("Int64")
    df.to_parquet(p.processed_dir / "papers.parquet", index=False)
    p.dataset_manifest.parent.mkdir(parents=True)
    p.dataset_manifest.write_text(json.dumps(
        {"files": {"papers": {"sha256": sha256_file(p.processed_dir / "papers.parquet")}}}))
    return p


def test_bm25_returns_shared_schema(paths):
    corpus = Corpus.load(paths, verify_hash=True)
    build_bm25(corpus, paths.bm25_dir)
    idx = BM25Index(corpus, paths.bm25_dir)

    results = idx.search("attention transformer", k=3)
    assert results and results[0]["paper_id"] == "W1"
    for rank, r in enumerate(results, 1):
        assert tuple(r) == RESULT_FIELDS
        assert r["rank"] == rank and r["method"] == "bm25"
        assert isinstance(r["year"], int) and isinstance(r["score"], float)
    assert [r["score"] for r in results] == sorted((r["score"] for r in results), reverse=True)


def test_bm25_exclude_and_unknown_terms(paths):
    corpus = Corpus.load(paths)
    build_bm25(corpus, paths.bm25_dir)
    idx = BM25Index(corpus, paths.bm25_dir)
    assert "W1" not in [r["paper_id"] for r in idx.search("attention", k=3, exclude_ids={"W1"})]
    assert idx.search("zzzz qqqq", k=3) == []
    no_abs = idx.search("parsing", k=1)[0]
    assert no_abs["paper_id"] == "W4" and no_abs["abstract_snippet"] == "" and no_abs["venue"] is None


def test_index_rejects_other_dataset(paths):
    corpus = Corpus.load(paths)
    build_bm25(corpus, paths.bm25_dir)
    corpus.papers_sha256 = "different"
    with pytest.raises(RuntimeError, match="different dataset"):
        BM25Index(corpus, paths.bm25_dir)
