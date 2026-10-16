import json
from pathlib import Path

import pytest

from paperlens_data.config import PROFILES, DatasetConfig, config_for

REPO = Path(__file__).resolve().parents[3]
V1_MANIFEST = REPO / "data" / "metadata" / "openalex_nlp_v1.json"


def test_config_survives_json_round_trip():
    # ingest/preprocess skip logic compares the live config with the one stored in a manifest
    for cfg in PROFILES.values():
        assert json.loads(json.dumps(cfg.to_dict())) == cfg.to_dict()


@pytest.mark.skipif(not V1_MANIFEST.exists(), reason="v1 manifest not present")
def test_v1_config_still_matches_committed_manifest():
    # adding v2 options must not change v1: its manifest, parquet hash and indexes depend on it
    assert DatasetConfig().to_dict() == json.loads(V1_MANIFEST.read_text())["config"]


def test_v2_profile():
    v2 = config_for("openalex_nlp_v2")
    assert v2.max_papers is None and "language:" not in v2.api_filter
    assert v2.select.endswith(",best_oa_location")
    assert config_for("openalex_nlp_v2", 500).max_papers == 500
    dev = config_for("openalex_nlp_dev")
    assert dev.version == "openalex_nlp_dev" and dev.max_papers == 20_000 and "language:en" in dev.api_filter
