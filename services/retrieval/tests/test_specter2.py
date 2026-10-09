"""SPECTER2 checks. Skipped unless the model weights are already downloaded
(run `python -m paperlens_retrieval build` once), so CI stays offline and fast."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = Path(os.environ.get("PAPERLENS_MODEL_DIR", REPO_ROOT / "models"))
MANIFEST = REPO_ROOT / "artifacts" / "specter2_index_v1" / "manifest.json"

pytestmark = pytest.mark.skipif(not MANIFEST.exists() or not MODEL_DIR.exists(),
                                reason="SPECTER2 weights / index not built locally")


@pytest.fixture(scope="module")
def encoder():
    from paperlens_retrieval.specter2 import Specter2Encoder
    revisions = json.loads(MANIFEST.read_text())["hf_revisions"]
    return Specter2Encoder(device="cpu", revisions=revisions, model_dir=MODEL_DIR)


def test_embeddings_are_normalized_768d(encoder):
    v = encoder.encode(["Attention is all you need", "BERT"], "proximity")
    assert v.shape == (2, 768) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)


def test_adapters_are_active_and_distinct(encoder):
    text = ["BERT: pre-training of deep bidirectional transformers" + encoder.sep + "We introduce BERT."]
    prox, adhoc = encoder.encode(text, "proximity"), encoder.encode(text, "adhoc_query")
    assert (prox @ adhoc.T).item() < 0.99  # different adapters -> different vectors


def test_batching_does_not_change_embeddings(encoder):
    texts = ["short", "a much longer title about neural machine translation with attention", "medium length"]
    together = encoder.encode(texts, "proximity", batch_size=3)
    alone = np.vstack([encoder.encode([t], "proximity") for t in texts])
    assert np.allclose(together, alone, atol=1e-4)
