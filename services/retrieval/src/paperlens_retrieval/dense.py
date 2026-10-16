"""General-purpose dense encoders (compared with SPECTER2 in experiment content_v1).

Basseri, Protopapas et al. (2026) found general-purpose embedders far ahead of SPECTER2 for citation
recommendation (Recall@25 0.71 Qwen3-Embedding-8B, 0.62 bge-large vs 0.43 SPECTER2). We test the two
that fit an 8 GB GPU on our NLP corpus:

  bge-large   BAAI/bge-large-en-v1.5      335M params, [CLS] pooling, 1024-d
  qwen3-0.6b  Qwen/Qwen3-Embedding-0.6B   0.6B params, last-token pooling, 1024-d, fp16

Documents are encoded as "title. abstract" (no instruction). Short free-text queries get each model's
recommended query instruction; a paper used as the query reuses its stored document vector, which is
the symmetric related-paper setting. Index layout and versioning mirror specter2.py: exact Hugging Face
commits, a FAISS IndexFlatIP over L2-normalized vectors, and a manifest tied to the dataset hash.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Collection
from pathlib import Path

import faiss
import numpy as np
import torch

from .config import Paths
from .corpus import Corpus
from .specter2 import fetch_model, resolve_device
from .versioning import utc_now, write_manifest

log = logging.getLogger(__name__)

DENSE_MODELS: dict[str, dict] = {
    "bge-large": {"repo": "BAAI/bge-large-en-v1.5", "pooling": "cls", "dtype": "float32", "padding_side": "right",
                  "query_prefix": "Represent this sentence for searching relevant passages: "},
    "qwen3-0.6b": {"repo": "Qwen/Qwen3-Embedding-0.6B", "pooling": "last", "dtype": "float16", "padding_side": "left",
                   "query_prefix": "Instruct: Given a description of a research topic, retrieve related "
                                   "scientific papers\nQuery: "},
}
MAX_LENGTH = 512
BATCH_SIZE = 32
# only what transformers needs: safetensors weights + config/tokenizer (repos also ship ONNX and .bin copies)
ALLOW_PATTERNS = ["*.json", "*.txt", "*.safetensors", "tokenizer*", "vocab*", "merges*", "*.model"]


def index_dir(paths: Paths, name: str) -> Path:
    return paths.artifacts_dir / f"dense_{name}_v1"


def doc_text(paper: dict) -> str:
    return f"{paper['title']}. {paper['abstract']}" if paper["abstract"] else paper["title"]


class DenseEncoder:
    def __init__(self, name: str, device: str = "auto", revision: str | None = None, model_dir: Path | None = None):
        from transformers import AutoModel, AutoTokenizer

        self.name, self.spec = name, DENSE_MODELS[name]
        path, self.revision = fetch_model(self.spec["repo"], model_dir or Paths().model_dir, revision, ALLOW_PATTERNS)
        self.device = resolve_device(device)
        dtype = torch.float16 if (self.spec["dtype"] == "float16" and self.device == "cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(path, padding_side=self.spec["padding_side"])
        self.model = AutoModel.from_pretrained(path, torch_dtype=dtype).to(self.device).eval()
        log.info("%s loaded on %s (%s@%s, %s)", name, self.device, self.spec["repo"], self.revision[:8], dtype)

    @torch.inference_mode()
    def encode(self, texts: list[str], batch_size: int = BATCH_SIZE, log_every: int = 0) -> np.ndarray:
        order = np.argsort([-len(t) for t in texts])
        out: np.ndarray | None = None
        for b, start in enumerate(range(0, len(texts), batch_size)):
            idx = order[start:start + batch_size]
            inputs = self.tokenizer([texts[i] for i in idx], padding=True, truncation=True, max_length=MAX_LENGTH,
                                    return_tensors="pt").to(self.device)
            hidden = self.model(**inputs).last_hidden_state
            # CLS = first token; with left padding the last position is every sequence's final token
            vec = hidden[:, 0] if self.spec["pooling"] == "cls" else hidden[:, -1]
            vec = torch.nn.functional.normalize(vec.float(), dim=-1).cpu().numpy()
            if out is None:
                out = np.empty((len(texts), vec.shape[1]), dtype=np.float32)
            out[idx] = vec
            if log_every and (b + 1) % log_every == 0:
                log.info("%s: encoded %d/%d", self.name, min(start + batch_size, len(texts)), len(texts))
        return out

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode([self.spec["query_prefix"] + query])


def build_dense(corpus: Corpus, name: str, paths: Paths, device: str = "auto") -> dict:
    enc = DenseEncoder(name, device)
    texts = [doc_text(r) for r in corpus.records]
    if enc.device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    emb = enc.encode(texts, log_every=100)
    if enc.device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    out = index_dir(paths, name)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", emb)
    faiss.write_index(index, str(out / "index.faiss"))
    (out / "doc_ids.json").write_text(json.dumps(corpus.papers["paper_id"].tolist()))
    manifest = {
        "index_version": out.name, "method": f"dense:{name}", "model": enc.spec["repo"], "hf_revision": enc.revision,
        "pooling": enc.spec["pooling"], "normalization": "L2", "input_format": "title. abstract (title only if missing)",
        "query_prefix": enc.spec["query_prefix"], "max_length": MAX_LENGTH, "dtype": enc.spec["dtype"],
        "embedding_dim": int(emb.shape[1]), "device": enc.device,
        "device_name": torch.cuda.get_device_name(0) if enc.device == "cuda" else "cpu",
        "vector_index": {"type": "faiss.IndexFlatIP", "faiss_version": faiss.__version__, "ntotal": int(index.ntotal)},
        "dataset_version": corpus.dataset_version, "dataset_papers_sha256": corpus.papers_sha256,
        "num_docs": len(corpus), "encode_seconds": round(seconds, 1), "docs_per_second": round(len(corpus) / seconds, 1),
        "built_at": utc_now(),
    }
    write_manifest(out, manifest)
    log.info("built %s: %d x %d in %.0fs", out.name, *emb.shape, seconds)
    return manifest


class DenseIndex:
    """Stored document vectors + FAISS search. The encoder is only loaded for free-text queries."""

    def __init__(self, corpus: Corpus, name: str, paths: Paths):
        d = index_dir(paths, name)
        self.manifest = json.loads((d / "manifest.json").read_text())
        if self.manifest["dataset_papers_sha256"] != corpus.papers_sha256:
            raise RuntimeError(f"{d} was built from a different dataset; rebuild it")
        if json.loads((d / "doc_ids.json").read_text()) != corpus.papers["paper_id"].tolist():
            raise RuntimeError(f"{d} row order does not match the corpus; rebuild it")
        self.name, self.corpus, self.paths = name, corpus, paths
        self.index = faiss.read_index(str(d / "index.faiss"))
        self.embeddings = np.load(d / "embeddings.npy", mmap_mode="r")
        self._encoder: DenseEncoder | None = None

    def search_vector(self, qvec: np.ndarray, k: int, exclude_ids: Collection[str] = ()) -> list[tuple[str, float]]:
        scores, rows = self.index.search(qvec.astype(np.float32), min(len(self.corpus), k + len(exclude_ids)))
        hits = [(self.corpus.records[int(r)]["paper_id"], float(s)) for r, s in zip(rows[0], scores[0]) if r >= 0]
        return [(p, s) for p, s in hits if p not in exclude_ids][:k]

    def search_by_paper(self, paper_id: str, k: int, exclude_ids: Collection[str] = ()) -> list[tuple[str, float]]:
        vec = np.asarray(self.embeddings[self.corpus.id_to_row[paper_id]])[None, :]
        return self.search_vector(vec, k, {paper_id, *exclude_ids})

    def search(self, query: str, k: int, exclude_ids: Collection[str] = ()) -> list[tuple[str, float]]:
        if self._encoder is None:
            self._encoder = DenseEncoder(self.name, revision=self.manifest["hf_revision"], model_dir=self.paths.model_dir)
        return self.search_vector(self._encoder.encode_query(query), k, exclude_ids)
