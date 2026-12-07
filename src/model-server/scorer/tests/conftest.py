"""Shared fakes for the scorer tests: a tiny stand-in for SigLIP 2 and its processor, and a model folder on disk."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

import pytest
import torch
import transformers
from PIL import Image

import server

SCALE, BIAS = 10.0, -2.0
# Image embedding, and the embedding of the i-th text sent (rows not normalised on purpose: the server must do it).
IMG_VEC = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
TXT_TABLE = torch.tensor([[2.0, 0.0, 0.0, 0.0],    # same direction as the image -> cosine 1
                          [0.0, 3.0, 0.0, 0.0],    # orthogonal -> cosine 0
                          [-1.0, 0.0, 0.0, 0.0],   # opposite -> cosine -1
                          [1.0, 1.0, 0.0, 0.0]])   # 45 degrees -> cosine 1/sqrt(2)


class Batch(dict):
    """What a transformers processor returns: a dict of tensors with .to(device)."""

    def to(self, device):
        return Batch({k: v.to(device) for k, v in self.items()})


class FakeProcessor:
    def __call__(self, images=None, text=None, **kwargs):
        if images is not None:
            return Batch(pixel_values=torch.ones(1, 3, 2, 2, dtype=torch.float64))
        ids = torch.tensor([[i % len(TXT_TABLE)] for i in range(len(text))], dtype=torch.long)
        return Batch(input_ids=ids)


class FakeModel:
    dtype = torch.float32

    def __init__(self, scale: float = SCALE, bias: float = BIAS, wrap=None):
        self.logit_scale = torch.tensor(math.log(scale))
        self.logit_bias = torch.tensor(bias)
        self.wrap = wrap or (lambda t: t)  # how get_*_features packs its output (tensor, tuple, object)
        self.seen_pixel_dtype = None

    def to(self, device):
        return self

    def eval(self):
        return self

    def get_image_features(self, pixel_values):
        self.seen_pixel_dtype = pixel_values.dtype
        return self.wrap(IMG_VEC.clone())

    def get_text_features(self, input_ids):
        return self.wrap(TXT_TABLE[input_ids[:, 0]])


def image_b64(fmt: str = "PNG", size=(4, 3)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 10, 10)).save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def make_model_dir(root: Path, card: dict | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "preprocessor_config.json"):
        (root / name).write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"\0" * 128)
    if card is None:
        card = {"config": {"run_name": "run-42"}, "base_model": "google/siglip2-base",
                "export": {"logit_scale": SCALE, "logit_bias": BIAS}, "data": {"fingerprint": "abc"}}
    (root / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    return root


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    """Each test starts with an empty server state and a known API key."""
    monkeypatch.setattr(server, "_state", {"model": None, "processor": None, "device": None, "scale": None,
                                           "bias": None, "model_id": None, "card": {}, "load_s": None})
    monkeypatch.setattr(server, "API_KEY", "k")


@pytest.fixture()
def fake_hf(monkeypatch):
    """Replace the transformers loaders with the fakes; returns the dict the fake model is put in."""
    made: dict = {}

    def load_model(path, **kwargs):
        made["model"], made["path"], made["kwargs"] = FakeModel(), path, kwargs
        return made["model"]

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", staticmethod(load_model))
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", staticmethod(lambda *a, **k: FakeProcessor()))
    return made


@pytest.fixture()
def loaded(monkeypatch):
    """Server state as after a successful _load, without touching disk."""
    server._state.update(model=FakeModel(), processor=FakeProcessor(), device="cpu", scale=SCALE, bias=BIAS,
                         model_id="run-42", card={}, load_s=0.0)
