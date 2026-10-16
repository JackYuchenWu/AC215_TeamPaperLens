"""Paths, versions and hyperparameters for the retrieval core.

Index versions are bumped by hand whenever the build recipe changes
(tokenizer, k1/b, model, adapter, pooling, ...). Each built index writes a
manifest.json recording these values plus the dataset version + hash it used.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DATASET_VERSION = os.environ.get("PAPERLENS_DATASET_VERSION", "openalex_nlp_v1")

BM25_VERSION = "bm25_v1"
BM25_PARAMS = {"k1": 1.5, "b": 0.75, "method": "lucene", "stopwords": "en", "stemmer": "english"}

SPECTER2_VERSION = "specter2_index_v1"
SPECTER2_BASE = "allenai/specter2_base"
SPECTER2_ADAPTERS = {
    # documents and paper-like queries (title + abstract)
    "proximity": "allenai/specter2",
    # short keyword-style queries; lives in the same space as proximity embeddings
    "adhoc_query": "allenai/specter2_adhoc_query",
}
SPECTER2_MAX_LENGTH = 512
SPECTER2_BATCH_SIZE = 32
# Queries with fewer words than this are treated as ad-hoc keyword queries.
ADHOC_QUERY_MAX_WORDS = 25


@dataclass(frozen=True)
class Paths:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("PAPERLENS_DATA_DIR", "data")))
    artifacts_dir: Path = field(default_factory=lambda: Path(os.environ.get("PAPERLENS_ARTIFACTS_DIR", "artifacts")))
    experiments_dir: Path = field(default_factory=lambda: Path(os.environ.get("PAPERLENS_EXPERIMENTS_DIR", "experiments")))
    log_dir: Path = field(default_factory=lambda: Path(os.environ.get("PAPERLENS_LOG_DIR", "logs")))
    model_dir: Path = field(default_factory=lambda: Path(os.environ.get("PAPERLENS_MODEL_DIR", "models")))
    dataset_version: str = DATASET_VERSION

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed" / self.dataset_version

    @property
    def dataset_manifest(self) -> Path:
        return self.data_dir / "metadata" / f"{self.dataset_version}.json"

    @property
    def bm25_dir(self) -> Path:
        return self.artifacts_dir / BM25_VERSION

    @property
    def specter2_dir(self) -> Path:
        return self.artifacts_dir / SPECTER2_VERSION
