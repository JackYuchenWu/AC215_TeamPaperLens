"""BM25 lexical baseline (bm25s, Lucene variant).

Indexed text = title + abstract (title only when the abstract is missing).
Tokenization: lowercase word tokens, English stopwords removed, Snowball
English stemmer. Query tokens that never appear in the corpus are ignored.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Collection
from pathlib import Path

import bm25s
import numpy as np
import Stemmer
from bm25s.tokenization import Tokenizer
from bm25s.utils import json_functions

from .config import BM25_PARAMS, BM25_VERSION
from .corpus import Corpus
from .schema import SearchResult, make_result
from .versioning import utc_now, write_manifest

log = logging.getLogger(__name__)

# bm25s switches to orjson whenever it is installed (chromadb-client brings it in), and orjson rejects the
# vocabulary's integer keys. Keep the standard library, which also keeps the saved index format unchanged.
json_functions.dumps = json_functions.dumps_with_builtin
json_functions.loads = json.loads


def _tokenizer() -> Tokenizer:
    return Tokenizer(stemmer=Stemmer.Stemmer(BM25_PARAMS["stemmer"]), stopwords=BM25_PARAMS["stopwords"])


def build_bm25(corpus: Corpus, out_dir: Path) -> dict:
    t0 = time.perf_counter()
    tok = _tokenizer()
    ids = tok.tokenize(corpus.papers["text"].tolist(), update_vocab=True, return_as="ids", show_progress=False)
    model = bm25s.BM25(k1=BM25_PARAMS["k1"], b=BM25_PARAMS["b"], method=BM25_PARAMS["method"])
    model.index(ids, show_progress=False)

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir)
    tok.save_vocab(out_dir)
    tok.save_stopwords(out_dir)
    (out_dir / "doc_ids.json").write_text(json.dumps(corpus.papers["paper_id"].tolist()))

    doc_lens = np.array([len(x) for x in ids])
    manifest = {
        "index_version": BM25_VERSION,
        "method": "bm25",
        "library": f"bm25s=={bm25s.__version__}",
        "params": BM25_PARAMS,
        "indexed_field": "title + '. ' + abstract (title only if abstract missing)",
        "dataset_version": corpus.dataset_version,
        "dataset_papers_sha256": corpus.papers_sha256,
        "num_docs": len(corpus),
        "vocab_size": len(tok.get_vocab_dict()),
        "mean_doc_tokens": round(float(doc_lens.mean()), 1),
        "build_seconds": round(time.perf_counter() - t0, 2),
        "built_at": utc_now(),
    }
    write_manifest(out_dir, manifest)
    log.info("built %s: %d docs, vocab %d, %.1fs", BM25_VERSION, len(corpus), manifest["vocab_size"],
             manifest["build_seconds"])
    return manifest


class BM25Index:
    def __init__(self, corpus: Corpus, index_dir: Path):
        self.manifest = json.loads((index_dir / "manifest.json").read_text())
        if self.manifest["dataset_papers_sha256"] != corpus.papers_sha256:
            raise RuntimeError(f"{index_dir} was built from a different dataset; rebuild the index")
        doc_ids = json.loads((index_dir / "doc_ids.json").read_text())
        if doc_ids != corpus.papers["paper_id"].tolist():
            raise RuntimeError(f"{index_dir} row order does not match the corpus; rebuild the index")
        self.corpus = corpus
        self.model = bm25s.BM25.load(index_dir)
        self.tok = _tokenizer()
        self.tok.load_vocab(index_dir)

    def search(self, query: str, k: int = 10, exclude_ids: Collection[str] = ()) -> list[SearchResult]:
        q = self.tok.tokenize([query], update_vocab=False, return_as="ids", show_progress=False)
        n = min(len(self.corpus), k + len(exclude_ids))
        rows, scores = self.model.retrieve(q, k=n, show_progress=False, n_threads=1)
        results: list[SearchResult] = []
        for row, score in zip(rows[0], scores[0]):
            if score <= 0:  # no query term matched; nothing further is relevant
                break
            paper = self.corpus.records[int(row)]
            if paper["paper_id"] in exclude_ids:
                continue
            results.append(make_result(paper, float(score), len(results) + 1, "bm25"))
            if len(results) == k:
                break
        return results
