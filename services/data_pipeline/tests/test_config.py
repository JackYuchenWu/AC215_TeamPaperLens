import json

from paperlens_data.config import DatasetConfig


def test_config_survives_json_round_trip():
    # ingest/preprocess skip logic compares the live config with the one stored in a manifest
    cfg = DatasetConfig()
    assert json.loads(json.dumps(cfg.to_dict())) == cfg.to_dict()
