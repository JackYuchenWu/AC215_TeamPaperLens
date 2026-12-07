"""Unit tests for the small backend building blocks: settings, the menu LRU cache, typed errors."""

from __future__ import annotations

import json

import pytest

from api.cache import LRU
from api.config import Settings
from api.errors import BadInput, GateRejected, ModelTimeout, ModelUnavailable, NothingToMatch, PipelineError


# --- Settings ----------------------------------------------------------------------------------------

def test_settings_defaults_and_env_aliases(monkeypatch):
    monkeypatch.setenv("TOP_K", "7")
    monkeypatch.setenv("DECISION_MODEL", "qwen")
    s = Settings()
    assert s.top_k == 7 and s.decision_model == "qwen"
    assert s.tau_none == 1.0 and s.tau_match == 0.0          # never abstain until calibrated


def test_origins_split_and_default():
    assert Settings(ALLOWED_ORIGINS="http://a, http://b ,").origins() == ["http://a", "http://b"]
    assert Settings(ALLOWED_ORIGINS=" , ").origins() == ["*"]


def test_model_card_overrides_thresholds(tmp_path):
    card = tmp_path / "model_card.json"
    card.write_text(json.dumps({"model": "m", "thresholds": {"tau_none": 0.4, "conf_high": 0.9}}), encoding="utf-8")
    s = Settings(MODEL_CARD_PATH=str(card))
    loaded = s.apply_model_card()
    assert loaded["model"] == "m" and s.tau_none == 0.4 and s.conf_high == 0.9
    assert s.tau_match == 0.0                                # untouched keys keep the env value


@pytest.mark.parametrize("content", [None, "{not json"])
def test_model_card_missing_or_broken_is_ignored(tmp_path, content):
    path = tmp_path / "card.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    s = Settings(MODEL_CARD_PATH=str(path))
    assert s.apply_model_card() == {} and s.tau_none == 1.0
    assert Settings().apply_model_card() == {}               # no path configured


# --- LRU cache ---------------------------------------------------------------------------------------

def test_lru_counts_hits_and_misses():
    c: LRU[str] = LRU(capacity=2)
    assert c.get("a") is None
    c.put("a", "A")
    assert c.get("a") == "A" and c.hits == 1 and c.misses == 1


def test_lru_evicts_the_least_recently_used():
    c: LRU[int] = LRU(capacity=2)
    c.put("a", 1)
    c.put("b", 2)
    c.get("a")              # a is now the most recent
    c.put("c", 3)           # evicts b
    assert len(c) == 2 and c.get("b") is None and c.get("a") == 1 and c.get("c") == 3


# --- typed errors ------------------------------------------------------------------------------------

@pytest.mark.parametrize("cls,status", [(BadInput, 400), (GateRejected, 422), (NothingToMatch, 422),
                                        (ModelUnavailable, 503), (ModelTimeout, 504), (PipelineError, 500)])
def test_errors_carry_http_status_and_detail(cls, status):
    err = cls("message", {"field": "dish_image"})
    assert err.status_code == status and err.message == "message" and err.detail == {"field": "dish_image"}
    assert cls("no detail").detail == {}


# --- startup wiring ----------------------------------------------------------------------------------

def test_build_components_wires_the_real_clients_from_settings():
    from api.clients.auth import IdTokenAuth
    from api.clients.d1 import D1Client
    from api.clients.scorer import ScorerClient
    from api.clients.vllm import VllmMenuReader
    from api.main import build_components

    c = build_components(Settings(VLLM_URL="https://reader.run.app/v1", SCORER_URL="http://scorer:8003",
                                  MODEL_AUTH="id-token", DECISION_MODEL="siglip"))
    assert isinstance(c.reader, VllmMenuReader) and c.reader.base_url == "https://reader.run.app/v1"
    assert isinstance(c.scorer, ScorerClient) and c.scorer.base_url == "http://scorer:8003"
    assert c.decider is None                                         # d1 only when DECISION_MODEL=d1
    assert isinstance(c.reader._http.auth, IdTokenAuth)              # https service -> identity token
    assert c.scorer._client.auth is None                             # plain http -> none
    assert isinstance(build_components(Settings(DECISION_MODEL="d1")).decider, D1Client)


def test_build_components_accepts_only_the_remote_backend():
    from api.main import build_components

    with pytest.raises(RuntimeError, match="must be remote"):
        build_components(Settings(MODEL_BACKEND="lite"))
