import json
import os

import numpy as np
import pytest

from paperlens_retrieval.vector_store import ChromaStore, ExactStore, collection_name


def _unit(rows, dim=8, seed=0):
    x = np.random.default_rng(seed).normal(size=(rows, dim)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_exact_store_matches_brute_force_order():
    emb = _unit(50)
    ids = [f"W{i}" for i in range(50)]
    store = ExactStore(emb, ids)
    q = emb[7]
    got = store.query(q, 10)
    want = np.argsort(-(emb @ q))[:10]
    assert [p for p, _ in got] == [ids[i] for i in want]
    assert got[0] == ("W7", pytest.approx(1.0, abs=1e-5))
    assert np.allclose(store.vector("W3"), emb[3])


def test_exact_store_caps_n_at_corpus_size():
    store = ExactStore(_unit(5), list("abcde"))
    assert len(store.query(_unit(1)[0], 100)) == 5


class FakeCollection:
    name = "specter2_index_v1__openalex_nlp_v1"

    def __init__(self, metadata):
        self.metadata = metadata


EXPECTED = {"embeddings_sha256": "abc", "num_docs": 3, "dataset_papers_sha256": "def"}


def test_chroma_store_accepts_matching_collection():
    ChromaStore(FakeCollection({**EXPECTED, "loading": False}), EXPECTED)


@pytest.mark.parametrize("meta", [
    {**EXPECTED, "loading": True},                               # load interrupted
    {k: v for k, v in EXPECTED.items()},                         # no loading flag: unknown state
    {**EXPECTED, "loading": False, "embeddings_sha256": "old"},  # vectors from another build
    {**EXPECTED, "loading": False, "num_docs": 2},
])
def test_chroma_store_refuses_stale_or_partial_collections(meta):
    with pytest.raises(RuntimeError, match="data-processor"):
        ChromaStore(FakeCollection(meta), EXPECTED)


def test_collection_name_is_versioned():
    assert collection_name("specter2_index_v1", "openalex_nlp_v1") == "specter2_index_v1__openalex_nlp_v1"


def _chroma_up() -> bool:
    try:
        import chromadb
        chromadb.HttpClient(host=os.environ.get("CHROMA_HOST", "localhost"),
                            port=int(os.environ.get("CHROMA_PORT", "8001"))).heartbeat()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _chroma_up(), reason="no ChromaDB server at CHROMA_HOST:CHROMA_PORT")
def test_chroma_round_trip(tmp_path, monkeypatch):
    """Load a tiny index into a real ChromaDB and check it returns the exact neighbours."""
    from paperlens_retrieval import vector_store

    emb, ids = _unit(40, dim=16, seed=1), [f"W{i}" for i in range(40)]
    np.save(tmp_path / "embeddings.npy", emb)
    (tmp_path / "doc_ids.json").write_text(json.dumps(ids))
    (tmp_path / "manifest.json").write_text(json.dumps({
        "index_version": "pytest_index", "dataset_version": "pytest_ds", "dataset_papers_sha256": "x",
        "num_docs": 40}))
    first = vector_store.load_into_chroma(tmp_path, force=True)
    again = vector_store.load_into_chroma(tmp_path)
    assert not first["skipped"] and again["skipped"]

    monkeypatch.setenv("PAPERLENS_VECTOR_STORE", "chroma")
    store = vector_store.open_store(tmp_path, ids)
    exact = ExactStore(emb, ids)
    assert [p for p, _ in store.query(emb[3], 5)] == [p for p, _ in exact.query(emb[3], 5)]
    assert np.allclose(store.vector("W9"), emb[9], atol=1e-6)
    vector_store._client().delete_collection(first["collection"])
