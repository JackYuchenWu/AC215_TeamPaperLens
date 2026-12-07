"""d1-server tests on CPU: a fake model with d1's ``system_one`` method stands in for LiquidAI/d1-2B and
``AutoModel.from_pretrained`` is patched to return it, so _load_model, the lifespan and /v1/ask run for real with
no download and no GPU. CUDA is faked by patching ``torch.cuda.is_available`` where the compile path needs it."""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
import torch
import transformers
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

import server

AUTH = {"Authorization": "Bearer k"}


class FakeD1:
    def __init__(self, result=None, compile_error: Exception | None = None):
        self.result = result
        self.compile_error = compile_error
        self.calls: list[dict] = []
        self.compiled = False
        self.device = None

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def compile(self):
        if self.compile_error:
            raise self.compile_error
        self.compiled = True

    def system_one(self, state, questions, media=None, set_size=16):
        self.calls.append({"state": state, "questions": questions, "media": media, "set_size": set_size})
        if self.result is not None:
            return self.result
        return {"answers": {k: np.float32(0.5) for k in questions}, "usage": {"tokens": np.int64(7)}}


def image_b64(size=(3, 2)) -> str:
    buf = io.BytesIO()
    Image.new("RGBA", size, (1, 2, 3, 255)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    monkeypatch.setattr(server, "_state", {"model": None, "device": None})
    monkeypatch.setattr(server, "API_KEY", "k")
    monkeypatch.setattr(server, "COMPILE", False)


@pytest.fixture()
def fake_load(monkeypatch):
    """Patch AutoModel.from_pretrained; returns a dict with the model built and the arguments it got."""
    made: dict = {"model": FakeD1()}

    def from_pretrained(name, **kwargs):
        made["name"], made["kwargs"] = name, kwargs
        return made["model"]

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", staticmethod(from_pretrained))
    return made


@pytest.fixture()
def loaded():
    server._state.update(model=FakeD1(), device="cpu")
    return server._state["model"]


def _ask(client, body, headers=AUTH):
    return client.post("/v1/ask", json=body, headers=headers)


# --- device and loading ------------------------------------------------------------------------------

def test_pick_device_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert server._pick_device() == ("cpu", torch.float32)


def test_pick_device_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert server._pick_device() == ("cuda", torch.bfloat16)


def test_load_model_cpu_through_lifespan(monkeypatch, fake_load):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(server, "COMPILE", True)  # compile is only tried on CUDA
    with TestClient(server.app) as client:
        h = client.get("/health").json()
    assert h == {"model": server.MODEL_ID, "revision": server.REVISION, "device": "cpu", "ready": True}
    assert fake_load["name"] == server.MODEL_ID
    assert fake_load["kwargs"] == {"revision": server.REVISION, "trust_remote_code": True, "dtype": torch.float32}
    assert fake_load["model"].device == "cpu" and not fake_load["model"].compiled


@pytest.mark.parametrize("compile_on", [True, False])
def test_load_model_cuda_compile_switch(monkeypatch, fake_load, compile_on):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(server, "COMPILE", compile_on)
    server._load_model()
    assert server._state["device"] == "cuda" and server._state["model"] is fake_load["model"]
    assert fake_load["kwargs"]["dtype"] == torch.bfloat16
    assert fake_load["model"].compiled is compile_on


def test_load_model_compile_failure_is_only_a_warning(monkeypatch, fake_load, caplog):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(server, "COMPILE", True)
    fake_load["model"] = FakeD1(compile_error=RuntimeError("no triton"))
    server._load_model()
    assert server._state["model"] is fake_load["model"] and not fake_load["model"].compiled
    assert "compile() failed" in caplog.text and "no triton" in caplog.text


def test_health_before_load():
    assert TestClient(server.app).get("/health").json()["ready"] is False


# --- _jsonable / _decode_image -----------------------------------------------------------------------

def test_jsonable_converts_numpy_torch_and_nesting():
    x = {1: np.float32(0.25), "arr": np.array([[1, 2], [3, 4]]), "t": torch.tensor([0.5, 1.5]),
         "scalar_t": torch.tensor(3), "b": np.bool_(True), "i": np.int64(9),
         "nested": [(np.int32(1), {"deep": torch.tensor([[True]])})], "plain": "s", "none": None}
    out = server._jsonable(x)
    assert out == {"1": 0.25, "arr": [[1, 2], [3, 4]], "t": [0.5, 1.5], "scalar_t": 3, "b": True, "i": 9,
                   "nested": [[1, {"deep": [[True]]}]], "plain": "s", "none": None}
    assert type(out["i"]) is int and type(out["b"]) is bool and type(out["1"]) is float


def test_decode_image_ok_and_bad():
    im = server._decode_image(image_b64((4, 5)))
    assert im.mode == "RGB" and im.size == (4, 5)
    for bad in ("%%%", base64.b64encode(b"nope").decode()):
        with pytest.raises(HTTPException) as e:
            server._decode_image(bad)
        assert e.value.status_code == 400


# --- /v1/ask -----------------------------------------------------------------------------------------

def test_ask_dict_output_unpacked(loaded):
    body = {"state": {"menu": ["a", "b"]}, "questions": {"gate": {"type": "yes_no"}, "pick": {"type": "choice"}},
            "set_size": 8}
    r = _ask(TestClient(server.app), body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["answers"] == {"gate": 0.5, "pick": 0.5} and out["usage"] == {"tokens": 7}
    assert isinstance(out["timing_ms"], int)
    call = loaded.calls[0]
    assert call["state"] == {"menu": ["a", "b"]} and call["set_size"] == 8 and call["media"] is None


def test_ask_dict_without_answers_key_is_returned_whole(loaded):
    loaded.result = {"gate": torch.tensor(1.0)}
    out = _ask(TestClient(server.app), {"questions": {"gate": {}}}).json()
    assert out["answers"] == {"gate": 1.0} and out["usage"] == {}


def test_ask_non_dict_output_is_rejected_by_response_model(loaded):
    # d1 returning a bare list cannot fit AskResponse.answers (a dict): the wrapper passes it through unchanged
    # (usage={}) and building AskResponse fails, so the client gets a 500 rather than a malformed 200.
    loaded.result = [np.float32(0.1), 0.2]
    with pytest.raises(ValidationError, match="answers"):
        TestClient(server.app).post("/v1/ask", json={"questions": {"q": {}}}, headers=AUTH)


def test_ask_with_image_passes_media(loaded):
    r = _ask(TestClient(server.app), {"state": "text", "questions": {"q": {}}, "image_b64": image_b64()})
    assert r.status_code == 200
    media = loaded.calls[0]["media"]
    assert len(media) == 1 and media[0].mode == "RGB"
    assert loaded.calls[0]["set_size"] == 16  # default


def test_ask_bad_image(loaded):
    r = _ask(TestClient(server.app), {"questions": {"q": {}}, "image_b64": "not-an-image"})
    assert r.status_code == 400 and not loaded.calls


def test_ask_empty_questions(loaded):
    r = _ask(TestClient(server.app), {"questions": {}})
    assert r.status_code == 400 and "must not be empty" in r.json()["detail"]


@pytest.mark.parametrize("set_size", [0, 65])
def test_ask_set_size_bounds(loaded, set_size):
    assert _ask(TestClient(server.app), {"questions": {"q": {}}, "set_size": set_size}).status_code == 422


def test_ask_model_not_loaded():
    r = _ask(TestClient(server.app), {"questions": {"q": {}}})
    assert r.status_code == 503 and "not loaded" in r.json()["detail"]


def test_ask_auth_not_configured(loaded, monkeypatch):
    monkeypatch.setattr(server, "API_KEY", "")
    assert _ask(TestClient(server.app), {"questions": {"q": {}}}).status_code == 503


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer nope"}])
def test_ask_wrong_key(loaded, headers):
    assert _ask(TestClient(server.app), {"questions": {"q": {}}}, headers=headers).status_code == 401
