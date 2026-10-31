"""API contract tests with fake components (no model downloads)."""

import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from api.main import Components, create_app
from dishmatch_core.ocr import OcrLine


class FakeMatcher:
    model_name = "fake-clip"

    def rank(self, image, names, template="food"):
        scores = np.linspace(0.9, 0.1, len(names))
        return [{"name": n, "score": float(s), "cosine": float(s) / 2} for n, s in zip(names, scores)]

    def embed_images(self, images):
        return np.zeros((len(images), 4), dtype=np.float32)


class FakeOcr:
    name = "fake-ocr"

    def read(self, image):
        return [OcrLine("MAINS", 0.99, [[0, 0], [10, 0], [10, 5], [0, 5]]),
                OcrLine("Kung Pao Chicken $12.50", 0.95, [[0, 10], [10, 10], [10, 15], [0, 15]]),
                OcrLine("Beef Chow Fun 11.00", 0.93, [[0, 20], [10, 20], [10, 25], [0, 25]])]


class FakeParser:
    name = "fake-parser"

    def extract(self, lines):
        return [l.split("$")[0].rsplit(" ", 1)[0].strip() for l in lines if any(ch.isdigit() for ch in l)]


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buf, format="PNG")
    return buf.getvalue()


def _client():
    comps = Components(matcher=FakeMatcher(), ocr=FakeOcr(), parser=FakeParser(), versions={"data_version": "test"})
    return TestClient(create_app(comps))


def test_health_and_version():
    c = _client()
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/api/version").json()["data_version"] == "test"


def test_match_flow():
    c = _client()
    r = c.post("/api/match", files={"dish_image": ("d.png", _png(), "image/png"),
                                    "menu_image": ("m.png", _png(), "image/png")}, data={"top_k": 2})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["menu"]["dish_names"] == ["Kung Pao Chicken", "Beef Chow Fun"]
    assert [x["name"] for x in body["ranking"]] == ["Kung Pao Chicken", "Beef Chow Fun"]
    assert body["ranking"][0]["rank"] == 1


def test_match_text_and_bad_image():
    c = _client()
    r = c.post("/api/match/text", files={"dish_image": ("d.png", _png(), "image/png")}, data={"dish_names": "A, B, C", "top_k": 1})
    assert r.status_code == 200 and len(r.json()["ranking"]) == 1
    r = c.post("/api/match/text", files={"dish_image": ("d.txt", b"nope", "text/plain")}, data={"dish_names": "A"})
    assert r.status_code == 400


def test_similar_without_chroma():
    c = _client()
    r = c.post("/api/similar", files={"dish_image": ("d.png", _png(), "image/png")})
    assert r.status_code == 503
