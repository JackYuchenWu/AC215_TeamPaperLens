"""Scorer tests on CPU: a tiny fake SigLIP (fixed embeddings) and processor stand in for the real model, so
_load, the lifespan and /v1/score run for real with no download and no GPU. The fake embeddings are chosen so
the expected cosines are known exactly (1, 0, -1, 1/sqrt(2)) and the scores can be checked by hand."""

from __future__ import annotations

import base64
import json
import math
from types import SimpleNamespace

import pytest
import torch
from fastapi import HTTPException
from fastapi.testclient import TestClient

import server
from conftest import BIAS, SCALE, FakeModel, image_b64, make_model_dir

AUTH = {"Authorization": "Bearer k"}


def _post(client, texts, img=None, headers=AUTH):
    return client.post("/v1/score", json={"image_b64": img or image_b64(), "texts": texts}, headers=headers)


# --- /v1/score maths ---------------------------------------------------------------------------------

def test_score_values_are_right(loaded):
    r = _post(TestClient(server.app), ["same", "orthogonal", "opposite", "diagonal"])
    assert r.status_code == 200, r.text
    body = r.json()
    want_cos = [1.0, 0.0, -1.0, 1 / math.sqrt(2)]
    assert body["cosine"] == pytest.approx(want_cos, abs=1e-6)
    assert all(-1.0 <= c <= 1.0 for c in body["cosine"])
    sig = [1 / (1 + math.exp(-(SCALE * c + BIAS))) for c in want_cos]
    assert body["p_match"] == pytest.approx(sig, abs=1e-6)
    exps = [math.exp(SCALE * c) for c in want_cos]
    assert body["p_choice"] == pytest.approx([e / sum(exps) for e in exps], abs=1e-6)
    assert sum(body["p_choice"]) == pytest.approx(1.0, abs=1e-6)
    assert body["scale"] == SCALE and body["bias"] == BIAS
    assert isinstance(body["timing_ms"], int) and body["timing_ms"] >= 0


def test_score_casts_pixels_to_model_dtype(loaded):
    _post(TestClient(server.app), ["same"])
    assert server._state["model"].seen_pixel_dtype == torch.float32  # processor gave float64


@pytest.mark.parametrize("wrap", [lambda t: SimpleNamespace(pooler_output=t), lambda t: (t, None)])
def test_score_handles_transformers5_and_tuple_outputs(loaded, wrap):
    server._state["model"] = FakeModel(wrap=wrap)
    r = _post(TestClient(server.app), ["same", "orthogonal", "opposite"])
    assert r.status_code == 200
    assert r.json()["cosine"] == pytest.approx([1.0, 0.0, -1.0], abs=1e-6)


def test_score_single_text_gives_choice_one(loaded):
    body = _post(TestClient(server.app), ["x"]).json()
    assert body["p_choice"] == pytest.approx([1.0])


def test_score_accepts_jpeg(loaded):
    r = _post(TestClient(server.app), ["same"], img=image_b64("JPEG"))
    assert r.status_code == 200


# --- /v1/score errors --------------------------------------------------------------------------------

def test_score_auth_not_configured(loaded, monkeypatch):
    monkeypatch.setattr(server, "API_KEY", "")
    assert _post(TestClient(server.app), ["a"]).status_code == 503


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "k"}])
def test_score_wrong_key(loaded, headers):
    assert _post(TestClient(server.app), ["a"], headers=headers).status_code == 401


def test_score_model_not_loaded():
    r = _post(TestClient(server.app), ["a"])
    assert r.status_code == 503 and "not loaded" in r.json()["detail"]


def test_score_too_many_texts(loaded, monkeypatch):
    monkeypatch.setattr(server, "MAX_TEXTS", 2)
    r = _post(TestClient(server.app), ["a", "b", "c"])
    assert r.status_code == 400 and "at most 2" in r.json()["detail"]


def test_score_empty_texts_rejected(loaded):
    assert _post(TestClient(server.app), []).status_code == 422


@pytest.mark.parametrize("bad", ["not base64 !!", base64.b64encode(b"definitely not an image").decode()])
def test_score_bad_image(loaded, bad):
    r = _post(TestClient(server.app), ["a"], img=bad)
    assert r.status_code == 400 and "not a valid image" in r.json()["detail"]


def test_decode_image_returns_rgb():
    from PIL import Image

    im = server._decode_image(image_b64(size=(5, 2)))
    assert isinstance(im, Image.Image) and im.mode == "RGB" and im.size == (5, 2)
    with pytest.raises(HTTPException) as e:
        server._decode_image("@@@")
    assert e.value.status_code == 400


# --- helpers -----------------------------------------------------------------------------------------

def test_pooled_three_shapes():
    t = torch.ones(1, 3)
    assert server._pooled(SimpleNamespace(pooler_output=t)) is t
    assert server._pooled((t, "rest")) is t
    assert server._pooled([t]) is t
    assert server._pooled(t) is t
    # an output object whose pooler_output is None falls through to "use as is"
    obj = SimpleNamespace(pooler_output=None)
    assert server._pooled(obj) is obj


def test_check_scale_bias_ok_within_one_percent():
    server._check_scale_bias({"export": {"logit_scale": 10.0, "logit_bias": -2.0}}, 10.05, -2.01)


@pytest.mark.parametrize("scale,bias", [(11.0, -2.0), (10.0, -2.5)])
def test_check_scale_bias_mismatch_raises(scale, bias):
    with pytest.raises(RuntimeError, match="not exported correctly"):
        server._check_scale_bias({"export": {"logit_scale": 10.0, "logit_bias": -2.0}}, scale, bias)


@pytest.mark.parametrize("card", [{}, {"export": None}, {"export": {"logit_scale": 10.0}}, {"export": {"logit_bias": 1.0}}])
def test_check_scale_bias_missing_only_warns(card, caplog):
    server._check_scale_bias(card, 99.0, 99.0)
    assert "not verified" in caplog.text


# --- _stage ------------------------------------------------------------------------------------------

def test_stage_disabled_returns_source(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "LOCAL_COPY", False)
    src = make_model_dir(tmp_path / "m")
    assert server._stage(src) == src


def test_stage_copies_with_card_last(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "LOCAL_COPY", True)
    monkeypatch.setattr(server, "LOCAL_DIR", str(tmp_path / "local"))
    src = make_model_dir(tmp_path / "m")
    (src / "zzz.txt").write_text("last alphabetically", encoding="utf-8")
    (src / "subdir").mkdir()  # directories are not copied
    order = []
    real_open = open

    def spy_open(path, mode="r", *a, **k):
        if "w" in mode:
            order.append(str(path).replace("\\", "/").rsplit("/", 1)[-1])
        return real_open(path, mode, *a, **k)

    monkeypatch.setattr("builtins.open", spy_open)
    dst = server._stage(src)
    monkeypatch.undo()  # restore open before asserting with pytest internals
    assert dst == tmp_path / "local" / "m"
    assert order[-1] == "model_card.json" and "zzz.txt" in order
    assert sorted(p.name for p in dst.iterdir()) == sorted(p.name for p in src.iterdir() if p.is_file())
    assert (dst / "model.safetensors").read_bytes() == (src / "model.safetensors").read_bytes()


def test_stage_reuses_complete_copy_and_redoes_partial(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "LOCAL_COPY", True)
    monkeypatch.setattr(server, "LOCAL_DIR", str(tmp_path / "local"))
    src = make_model_dir(tmp_path / "m")
    dst = server._stage(src)
    (dst / "config.json").write_text('{"marker": 1}', encoding="utf-8")
    assert server._stage(src) == dst
    assert json.loads((dst / "config.json").read_text())["marker"] == 1  # complete copy reused, not recopied
    (dst / "model_card.json").unlink()  # simulate an interrupted copy
    (dst / "stale.bin").write_bytes(b"x")
    server._stage(src)
    assert (dst / "model_card.json").exists() and not (dst / "stale.bin").exists()
    assert json.loads((dst / "config.json").read_text()) == {}


# --- _load and lifespan ------------------------------------------------------------------------------

def test_load_requires_model_dir(monkeypatch):
    monkeypatch.setattr(server, "MODEL_DIR", "")
    with pytest.raises(RuntimeError, match="SCORER_MODEL_DIR"):
        server._load()


def test_load_requires_files(tmp_path, monkeypatch):
    src = make_model_dir(tmp_path / "m")
    (src / "model.safetensors").unlink()
    monkeypatch.setattr(server, "MODEL_DIR", str(src))
    with pytest.raises(RuntimeError, match="model.safetensors"):
        server._load()


def test_load_and_health_through_lifespan(tmp_path, monkeypatch, fake_hf):
    src = make_model_dir(tmp_path / "m")
    monkeypatch.setattr(server, "MODEL_DIR", str(src))
    monkeypatch.setattr(server, "LOCAL_COPY", True)
    monkeypatch.setattr(server, "LOCAL_DIR", str(tmp_path / "local"))
    with TestClient(server.app) as client:
        h = client.get("/health").json()
        assert h["ready"] is True and h["model_id"] == "run-42" and h["device"] == "cpu"
        assert h["scale"] == pytest.approx(SCALE) and h["bias"] == pytest.approx(BIAS)
        assert h["base_model"] == "google/siglip2-base" and h["data"] == "abc" and h["model_dir"] == str(src)
        assert _post(client, ["same"]).json()["cosine"] == pytest.approx([1.0], abs=1e-6)
    assert fake_hf["path"] == str(tmp_path / "local" / "m")  # loaded from the local copy
    assert fake_hf["kwargs"] == {"dtype": torch.float32, "local_files_only": True}


def test_load_falls_back_to_folder_name_and_rejects_bad_export(tmp_path, monkeypatch, fake_hf):
    monkeypatch.setattr(server, "LOCAL_COPY", False)
    src = make_model_dir(tmp_path / "plain", card={})
    monkeypatch.setattr(server, "MODEL_DIR", str(src))
    server._load()
    assert server._state["model_id"] == "plain" and server._state["card"] == {}
    bad = make_model_dir(tmp_path / "bad", card={"export": {"logit_scale": 50.0, "logit_bias": BIAS}})
    monkeypatch.setattr(server, "MODEL_DIR", str(bad))
    with pytest.raises(RuntimeError, match="not exported correctly"):
        server._load()


def test_health_before_load():
    h = TestClient(server.app).get("/health").json()
    assert h["ready"] is False and h["model_id"] is None and h["base_model"] is None and h["data"] is None
