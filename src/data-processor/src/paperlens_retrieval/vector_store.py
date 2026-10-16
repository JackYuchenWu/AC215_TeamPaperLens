"""Where SPECTER2 vectors are searched: ChromaDB (served) or an exact in-process store (tests, local runs).

The versioned source of truth is artifacts/<index>/embeddings.npy + doc_ids.json + manifest.json. The
data-processor loads those vectors into a ChromaDB collection named after the index and dataset versions;
the collection's metadata records the embeddings' sha256, and readers refuse a collection whose hash or
size does not match the files, so a stale vector database can never serve a newer corpus.

  PAPERLENS_VECTOR_STORE=chroma   ChromaDB at CHROMA_HOST:CHROMA_PORT (HNSW, cosine; docker compose default)
  PAPERLENS_VECTOR_STORE=exact    numpy inner product over the normalized vectors (exact cosine; local default)

Both return (paper_id, cosine similarity) pairs, best first.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)

# HNSW settings: on 19k x 768 vectors these return 99.9% of the exact top 100 (measured, docs/retrieval_core.md)
HNSW = {"space": "cosine", "ef_construction": 200, "max_neighbors": 32, "ef_search": 200}
BATCH = 1000


def backend() -> str:
    return os.environ.get("PAPERLENS_VECTOR_STORE", "exact").lower()


def chroma_address() -> tuple[str, int]:
    return os.environ.get("CHROMA_HOST", "localhost"), int(os.environ.get("CHROMA_PORT", "8001"))


def collection_name(index_version: str, dataset_version: str) -> str:
    return f"{index_version}__{dataset_version}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class VectorStore(Protocol):
    name: str

    def query(self, vec: np.ndarray, n: int) -> list[tuple[str, float]]: ...

    def vector(self, paper_id: str) -> np.ndarray: ...


class ExactStore:
    """Exact cosine search: one matrix product over the L2-normalized vectors (a few ms at 19k x 768)."""

    name = "exact"

    def __init__(self, embeddings: np.ndarray, ids: list[str]):
        self.embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.ids = ids
        self.row = {pid: i for i, pid in enumerate(ids)}

    def query(self, vec: np.ndarray, n: int) -> list[tuple[str, float]]:
        scores = self.embeddings @ vec.reshape(-1).astype(np.float32)
        n = min(n, len(scores))
        top = np.argpartition(-scores, n - 1)[:n]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(self.ids[i], float(scores[i])) for i in top]

    def vector(self, paper_id: str) -> np.ndarray:
        return self.embeddings[self.row[paper_id]]


class ChromaStore:
    """A ChromaDB collection holding exactly the vectors in an index directory (verified by sha256)."""

    name = "chroma"

    def __init__(self, collection, expected: dict):
        meta = collection.metadata or {}
        if meta.get("loading", True):
            raise RuntimeError(f"ChromaDB collection {collection.name!r} was not fully loaded. "
                               "Run the data-processor to (re)load it.")
        for key in ("embeddings_sha256", "num_docs", "dataset_papers_sha256"):
            if meta.get(key) != expected[key]:
                raise RuntimeError(
                    f"ChromaDB collection {collection.name!r} does not match the index files ({key}: "
                    f"{meta.get(key)!r} != {expected[key]!r}). Run the data-processor to (re)load it.")
        self.collection = collection

    def query(self, vec: np.ndarray, n: int) -> list[tuple[str, float]]:
        r = self.collection.query(query_embeddings=vec.reshape(1, -1).astype(np.float32), n_results=n,
                                  include=["distances"])
        # cosine space: distance = 1 - cosine similarity
        return [(pid, 1.0 - float(d)) for pid, d in zip(r["ids"][0], r["distances"][0])]

    def vector(self, paper_id: str) -> np.ndarray:
        r = self.collection.get(ids=[paper_id], include=["embeddings"])
        if not r["ids"]:
            raise KeyError(paper_id)
        return np.asarray(r["embeddings"][0], dtype=np.float32)


def _client(host: str | None = None, port: int | None = None, retries: int = 30):
    import chromadb  # chromadb-client: HTTP only, no local database

    default_host, default_port = chroma_address()
    host, port = host or default_host, port or default_port
    for attempt in range(retries):
        try:
            client = chromadb.HttpClient(host=host, port=port)
            client.heartbeat()
            return client
        except Exception as exc:  # server still starting
            if attempt == retries - 1:
                raise RuntimeError(f"ChromaDB not reachable at {host}:{port}: {exc}") from exc
            time.sleep(2)


def expected_metadata(index_dir: Path) -> dict:
    manifest = json.loads((index_dir / "manifest.json").read_text())
    return {
        "index_version": manifest["index_version"],
        "dataset_version": manifest["dataset_version"],
        "dataset_papers_sha256": manifest["dataset_papers_sha256"],
        "embeddings_sha256": sha256_file(index_dir / "embeddings.npy"),
        "num_docs": int(manifest["num_docs"]),
    }


def load_into_chroma(index_dir: Path, force: bool = False) -> dict:
    """Create (or reuse) the collection for index_dir. Idempotent: skipped when hash and size match."""
    expected = expected_metadata(index_dir)
    name = collection_name(expected["index_version"], expected["dataset_version"])
    client = _client()
    existing = {c.name for c in client.list_collections()}
    if name in existing and not force:
        col = client.get_collection(name)
        try:
            ChromaStore(col, expected)
            if col.count() == expected["num_docs"]:
                log.info("ChromaDB collection %s is up to date (%d vectors) -- skipping", name, expected["num_docs"])
                return {"collection": name, "skipped": True, **expected}
            log.info("ChromaDB collection %s holds %d of %d vectors -- reloading", name, col.count(),
                     expected["num_docs"])
        except RuntimeError as exc:
            log.info("%s -- reloading", exc)
    if name in existing:
        client.delete_collection(name)

    emb = np.load(index_dir / "embeddings.npy").astype(np.float32)
    ids = json.loads((index_dir / "doc_ids.json").read_text())
    t = time.perf_counter()
    # the metadata (hash + size) is what readers verify; it is only correct once every batch is in
    col = client.create_collection(name, configuration={"hnsw": HNSW}, embedding_function=None,
                                   metadata={**expected, "loading": True})
    for s in range(0, len(ids), BATCH):
        col.add(ids=ids[s:s + BATCH], embeddings=emb[s:s + BATCH])
    col.modify(metadata={**expected, "loading": False})
    seconds = time.perf_counter() - t
    log.info("loaded %d vectors into ChromaDB collection %s in %.1fs", col.count(), name, seconds)
    return {"collection": name, "skipped": False, "load_seconds": round(seconds, 1), "hnsw": HNSW, **expected}


def open_store(index_dir: Path, ids: list[str]) -> VectorStore:
    """The vector store for an index directory, chosen by PAPERLENS_VECTOR_STORE."""
    if backend() == "chroma":
        expected = expected_metadata(index_dir)
        name = collection_name(expected["index_version"], expected["dataset_version"])
        client = _client()
        try:
            col = client.get_collection(name)
        except Exception as exc:
            raise RuntimeError(f"ChromaDB has no collection {name!r}; run the data-processor first") from exc
        store = ChromaStore(col, expected)
        log.info("vector store: ChromaDB collection %s at %s:%s", name, *chroma_address())
        return store
    log.info("vector store: exact in-process search over %s", index_dir / "embeddings.npy")
    return ExactStore(np.load(index_dir / "embeddings.npy"), ids)
