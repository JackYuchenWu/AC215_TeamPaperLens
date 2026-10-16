"""SPECTER2 semantic baseline: document vectors, served from ChromaDB.

Model: allenai/specter2_base + AdapterHub adapters (no fine-tuning by us).
  - documents and paper-like queries -> "proximity" adapter (allenai/specter2)
  - short keyword queries             -> "adhoc_query" adapter
Input  : title + [SEP] + abstract (title only if abstract missing), max 512 tokens
Pooling: [CLS] token of the last hidden state, then L2-normalized
Vectors: artifacts/specter2_index_v1/embeddings.npy is the versioned source of truth; the data-processor
         loads it into a ChromaDB collection (HNSW, cosine) that the API queries. See vector_store.py.

Exact Hugging Face commit hashes are resolved at build time, stored in the
index manifest, and reused at query time so queries are always encoded by the
same weights as the documents.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Collection
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from huggingface_hub import HfApi, snapshot_download

from .config import (
    ADHOC_QUERY_MAX_WORDS,
    SPECTER2_ADAPTERS,
    SPECTER2_BASE,
    SPECTER2_BATCH_SIZE,
    SPECTER2_MAX_LENGTH,
    SPECTER2_VERSION,
    Paths,
)
from .corpus import Corpus
from .schema import SearchResult, make_result
from .vector_store import HNSW, VectorStore, open_store, sha256_file
from .versioning import utc_now, write_manifest

log = logging.getLogger(__name__)

QueryMode = Literal["auto", "adhoc", "paper"]


def resolve_device(device: str = "auto") -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def fetch_model(repo: str, model_dir: Path, revision: str | None = None,
                allow_patterns: list[str] | None = None) -> tuple[Path, str]:
    """Download `repo` at an exact commit into model_dir/<org--name>/<sha>/ (plain files, no
    symlinks, so it works on Windows and in Docker volumes). Already-downloaded commits are
    used offline. `allow_patterns` limits the download (e.g. skip ONNX copies of the weights).
    Returns (local_path, commit_sha)."""
    if revision and (model_dir / repo.replace("/", "--") / revision / ".complete").exists():
        return model_dir / repo.replace("/", "--") / revision, revision
    sha = HfApi().model_info(repo, revision=revision).sha
    local = model_dir / repo.replace("/", "--") / sha
    if not (local / ".complete").exists():
        log.info("downloading %s@%s -> %s", repo, sha[:8], local)
        snapshot_download(repo, revision=sha, local_dir=local, allow_patterns=allow_patterns)
        (local / ".complete").touch()
    return local, sha


class Specter2Encoder:
    def __init__(self, device: str = "auto", revisions: dict[str, str] | None = None,
                 model_dir: Path | None = None):
        from adapters import AutoAdapterModel  # heavy imports kept local
        from transformers import AutoTokenizer

        revisions = revisions or {}
        model_dir = model_dir or Paths().model_dir
        repos = [SPECTER2_BASE, *SPECTER2_ADAPTERS.values()]
        fetched = {r: fetch_model(r, model_dir, revisions.get(r)) for r in repos}
        self.snapshots = {r: path for r, (path, _) in fetched.items()}
        self.revisions = {r: sha for r, (_, sha) in fetched.items()}

        self.device = resolve_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.snapshots[SPECTER2_BASE])
        self.model = AutoAdapterModel.from_pretrained(self.snapshots[SPECTER2_BASE])
        for name, repo in SPECTER2_ADAPTERS.items():
            self.model.load_adapter(str(self.snapshots[repo]), load_as=name, set_active=False)
        # The first activation runs an internal dummy pass with no adapter active yet, which makes
        # `adapters` log a misleading "none are activated" warning. Our real forward passes always
        # have an adapter active (see tests/test_specter2.py), so silence that one call.
        mixin_log = logging.getLogger("adapters.model_mixin")
        level = mixin_log.level
        mixin_log.setLevel(logging.ERROR)
        try:
            self.model.set_active_adapters("proximity")
        finally:
            mixin_log.setLevel(level)
        self.model.to(self.device).eval()
        self._lock = threading.Lock()  # active adapter is model-global state
        log.info("SPECTER2 loaded on %s (revisions %s)", self.device,
                 {k: v[:8] for k, v in self.revisions.items()})

    @property
    def sep(self) -> str:
        return self.tokenizer.sep_token

    @torch.inference_mode()
    def encode(self, texts: list[str], adapter: str, batch_size: int = SPECTER2_BATCH_SIZE,
               log_every: int = 0) -> np.ndarray:
        """Encode texts -> (n, 768) float32, L2-normalized."""
        order = np.argsort([-len(t) for t in texts])  # length-sorted batches = less padding
        out = np.empty((len(texts), self.model.config.hidden_size), dtype=np.float32)
        with self._lock:
            self.model.set_active_adapters(adapter)
            for b, start in enumerate(range(0, len(texts), batch_size)):
                idx = order[start:start + batch_size]
                inputs = self.tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                                        max_length=SPECTER2_MAX_LENGTH, return_tensors="pt",
                                        return_token_type_ids=False).to(self.device)
                cls = self.model(**inputs).last_hidden_state[:, 0, :]
                out[idx] = torch.nn.functional.normalize(cls, dim=-1).float().cpu().numpy()
                if log_every and (b + 1) % log_every == 0:
                    log.info("encoded %d/%d", min(start + batch_size, len(texts)), len(texts))
        return out

    def encode_query(self, query: str, mode: QueryMode = "auto") -> np.ndarray:
        if mode == "auto":
            mode = "adhoc" if len(query.split()) < ADHOC_QUERY_MAX_WORDS else "paper"
        adapter = "adhoc_query" if mode == "adhoc" else "proximity"
        return self.encode([query], adapter)

    def is_truncated(self, text: str) -> bool:
        """True if encoding `text` drops tokens beyond SPECTER2_MAX_LENGTH."""
        # at most one token per character, plus [CLS] and [SEP]
        if len(text) + 2 <= SPECTER2_MAX_LENGTH:
            return False
        return len(self.tokenizer(text, truncation=False)["input_ids"]) > SPECTER2_MAX_LENGTH


def build_specter2(corpus: Corpus, out_dir: Path, device: str = "auto",
                   batch_size: int = SPECTER2_BATCH_SIZE) -> dict:
    enc = Specter2Encoder(device=device)
    texts = [corpus.paper_doc_text(i, enc.sep) for i in range(len(corpus))]

    if enc.device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    emb = enc.encode(texts, "proximity", batch_size=batch_size, log_every=100)
    if enc.device == "cuda":
        torch.cuda.synchronize()
    encode_s = time.perf_counter() - t0

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", emb)
    (out_dir / "index.faiss").unlink(missing_ok=True)   # pre-ChromaDB builds also wrote a FAISS index
    (out_dir / "doc_ids.json").write_text(json.dumps(corpus.papers["paper_id"].tolist()))

    n_tok = [len(enc.tokenizer(t, truncation=False)["input_ids"]) for t in texts[:2000]]
    manifest = {
        "index_version": SPECTER2_VERSION,
        "method": "specter2",
        "base_model": SPECTER2_BASE,
        "adapters": SPECTER2_ADAPTERS,
        "document_adapter": "proximity",
        "hf_revisions": enc.revisions,
        "embedding_dim": int(emb.shape[1]),
        "pooling": "CLS token (last_hidden_state[:, 0])",
        "normalization": "L2",
        "input_format": "title + [SEP] + abstract (title only if abstract missing)",
        "max_length": SPECTER2_MAX_LENGTH,
        "pct_docs_truncated_sample2000": round(100 * float(np.mean(np.array(n_tok) > SPECTER2_MAX_LENGTH)), 2),
        "batch_size": batch_size,
        "dtype": "float32",
        "device": enc.device,
        "device_name": torch.cuda.get_device_name(0) if enc.device == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "vector_index": {"type": "ChromaDB collection (HNSW)", "metric": "cosine", "hnsw": HNSW,
                         "source": "embeddings.npy", "ntotal": int(emb.shape[0])},
        "embeddings_sha256": sha256_file(out_dir / "embeddings.npy"),
        "dataset_version": corpus.dataset_version,
        "dataset_papers_sha256": corpus.papers_sha256,
        "num_docs": len(corpus),
        "encode_seconds": round(encode_s, 1),
        "docs_per_second": round(len(corpus) / encode_s, 1),
        "embeddings_bytes": int(emb.nbytes),
        "built_at": utc_now(),
    }
    write_manifest(out_dir, manifest)
    log.info("built %s: %d x %d on %s in %.1fs (%.0f docs/s)", SPECTER2_VERSION, *emb.shape, enc.device,
             encode_s, manifest["docs_per_second"])
    return manifest


def upgrade_manifest(index_dir: Path) -> bool:
    """Bring a pre-ChromaDB index (FAISS file, no embeddings hash) up to the current layout without
    re-encoding: the vectors are unchanged, only how they are served. Returns True if it changed anything."""
    manifest = json.loads((index_dir / "manifest.json").read_text())
    if "embeddings_sha256" in manifest:
        return False
    manifest["vector_index"] = {"type": "ChromaDB collection (HNSW)", "metric": "cosine", "hnsw": HNSW,
                                "source": "embeddings.npy", "ntotal": int(manifest["num_docs"]),
                                "previously": manifest.get("vector_index")}
    manifest["embeddings_sha256"] = sha256_file(index_dir / "embeddings.npy")
    manifest["manifest_upgraded_at"] = utc_now()
    # not write_manifest(): that stamps the current commit, but these vectors were built by the original one
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (index_dir / "index.faiss").unlink(missing_ok=True)
    log.info("upgraded %s/manifest.json to the ChromaDB layout (vectors unchanged)", index_dir)
    return True


class Specter2Index:
    def __init__(self, corpus: Corpus, index_dir: Path, device: str = "auto"):
        self.manifest = json.loads((index_dir / "manifest.json").read_text())
        if self.manifest["dataset_papers_sha256"] != corpus.papers_sha256:
            raise RuntimeError(f"{index_dir} was built from a different dataset; rebuild the index")
        if json.loads((index_dir / "doc_ids.json").read_text()) != corpus.papers["paper_id"].tolist():
            raise RuntimeError(f"{index_dir} row order does not match the corpus; rebuild the index")
        self.corpus = corpus
        self.store: VectorStore = open_store(index_dir, corpus.papers["paper_id"].tolist())
        # same weights as the indexed documents
        self.encoder = Specter2Encoder(device=device, revisions=self.manifest["hf_revisions"])
        # The first forward pass is ~1 s slower (kernel/allocator init); pay it at startup, not on a user query.
        t = time.perf_counter()
        self.encoder.encode_query("warm-up query", "adhoc")
        self.encoder.encode_query("warm-up " * 200, "paper")
        log.info("SPECTER2 warm-up done in %.0f ms", 1000 * (time.perf_counter() - t))

    def embedding(self, paper_id: str) -> np.ndarray:
        return self.store.vector(paper_id)[None, :]

    def search_vector(self, qvec: np.ndarray, k: int, exclude_ids: Collection[str] = ()) -> list[SearchResult]:
        n = min(len(self.corpus), k + len(exclude_ids))
        results: list[SearchResult] = []
        for paper_id, score in self.store.query(qvec, n):
            if paper_id in exclude_ids:
                continue
            paper = self.corpus.records[self.corpus.id_to_row[paper_id]]
            results.append(make_result(paper, score, len(results) + 1, "specter2"))
            if len(results) == k:
                break
        return results

    def search(self, query: str, k: int = 10, exclude_ids: Collection[str] = (),
               mode: QueryMode = "auto") -> list[SearchResult]:
        return self.search_vector(self.encoder.encode_query(query, mode), k, exclude_ids)
