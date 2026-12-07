"""Unit tests for the model-backed adapters: ChromaDB client, CLIP matcher, OCR engines, LLM parser.

These modules import heavy libraries (chromadb, torch, transformers, paddleocr, pytesseract)
lazily, inside functions. The tests put small fake modules in ``sys.modules`` with
``monkeypatch.setitem``, so they run in the api-service environment (no torch, no Paddle, no
Tesseract binary, no ChromaDB server, no weights) and exercise our own glue code: retries,
batching, L2 normalisation, reading order, Paddle 2.x/3.x result shapes, fallbacks.
"""

from __future__ import annotations

import sys
import types
from contextlib import nullcontext

import numpy as np
import pytest
from PIL import Image

from dishmatch_core import chroma_utils, clip_matcher, menu_parser, ocr
from dishmatch_core.menu_parser import LlmMenuParser, RuleBasedMenuParser, get_menu_parser
from dishmatch_core.ocr import OcrLine


def _box(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


# --- chroma_utils --------------------------------------------------------------------------------

def test_collection_name_is_slugged_and_capped():
    assert chroma_utils.collection_name("v1", "openai/clip-vit-base-patch32") == "dish-images-v1-openai-clip-vit-base-patch32"
    assert len(chroma_utils.collection_name("v1", "x" * 200)) == 63


def _fake_chromadb(monkeypatch, failures: int):
    calls = []

    class HttpClient:
        def __init__(self, host, port):
            calls.append((host, port))
            self.host, self.port = host, port

        def heartbeat(self):
            if len(calls) <= failures:
                raise ConnectionError("not ready")
            return 1

    monkeypatch.setitem(sys.modules, "chromadb", types.SimpleNamespace(HttpClient=HttpClient))
    return calls


def test_get_chroma_client_retries_until_heartbeat(monkeypatch):
    calls = _fake_chromadb(monkeypatch, failures=2)
    monkeypatch.setenv("CHROMA_HOST", "chroma.test")
    monkeypatch.setenv("CHROMA_PORT", "9999")
    client = chroma_utils.get_chroma_client(retries=5, wait=0)
    assert (client.host, client.port) == ("chroma.test", 9999)
    assert len(calls) == 3


def test_get_chroma_client_explicit_args_and_exhausted_retries(monkeypatch):
    calls = _fake_chromadb(monkeypatch, failures=10)
    with pytest.raises(RuntimeError, match="Could not reach ChromaDB at db:1234: not ready"):
        chroma_utils.get_chroma_client(host="db", port=1234, retries=3, wait=0)
    assert calls == [("db", 1234)] * 3


def test_get_chroma_client_defaults(monkeypatch):
    calls = _fake_chromadb(monkeypatch, failures=0)
    monkeypatch.delenv("CHROMA_HOST", raising=False)
    monkeypatch.delenv("CHROMA_PORT", raising=False)
    chroma_utils.get_chroma_client(wait=0)
    assert calls == [("chromadb", 8000)]


# --- clip_matcher with fake torch / transformers -------------------------------------------------

class FakeTensor:
    """The few torch.Tensor methods ClipMatcher uses, backed by numpy."""

    def __init__(self, arr):
        self.arr = np.asarray(arr, dtype=np.float32)

    def norm(self, dim=-1, keepdim=True):
        return FakeTensor(np.linalg.norm(self.arr, axis=dim, keepdims=keepdim))

    def __truediv__(self, other):
        return FakeTensor(self.arr / other.arr)

    def cpu(self):
        return self

    def numpy(self):
        return self.arr


class FakeBatch(dict):
    def to(self, device):
        self["device"] = device
        return self


class FakeClipProcessor:
    calls: list[dict] = []

    @classmethod
    def from_pretrained(cls, name):
        return cls()

    def __call__(self, images=None, text=None, return_tensors="pt", **kwargs):
        FakeClipProcessor.calls.append({"images": images, "text": text, **kwargs})
        if images is not None:  # one 3-d vector per image: its mean colour (+1 so it is never zero)
            return FakeBatch(x=[np.asarray(im, dtype=np.float32).mean(axis=(0, 1)) + 1 for im in images])
        return FakeBatch(x=[[len(t), t.count("a") + 1, 1.0] for t in text])


class FakeClipModel:
    def __init__(self):
        self.config = types.SimpleNamespace(projection_dim=3)

    @classmethod
    def from_pretrained(cls, name):
        return cls()

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def get_image_features(self, x, device):
        return FakeTensor(x)

    def get_text_features(self, x, device):
        return FakeTensor(x)


@pytest.fixture
def fake_torch(monkeypatch):
    threads = []
    torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        set_num_threads=threads.append,
        no_grad=nullcontext,
        float32="float32",
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    return threads


@pytest.fixture
def fake_clip(monkeypatch, fake_torch):
    FakeClipProcessor.calls = []
    monkeypatch.setitem(sys.modules, "transformers",
                        types.SimpleNamespace(CLIPModel=FakeClipModel, CLIPProcessor=FakeClipProcessor))
    monkeypatch.setenv("TORCH_NUM_THREADS", "2")
    return fake_torch


def test_rank_from_embeddings_softmax_order():
    img = np.array([1.0, 0.0])
    txt = np.array([[0.0, 1.0], [1.0, 0.0], [0.6, 0.8]])
    ranked = clip_matcher.ClipMatcher.rank_from_embeddings(img, txt, ["a", "b", "c"])
    assert [r["name"] for r in ranked] == ["b", "c", "a"]
    assert abs(sum(r["score"] for r in ranked) - 1.0) < 1e-9
    assert ranked[0]["cosine"] == pytest.approx(1.0) and ranked[1]["cosine"] == pytest.approx(0.6)
    assert clip_matcher.ClipMatcher.rank_from_embeddings(img, txt[:0], []) == []


def test_clip_matcher_embeds_and_ranks_with_fake_model(fake_clip, monkeypatch):
    monkeypatch.setenv("PRIMARY_CLIP_MODEL", "fake/clip")
    m = clip_matcher.ClipMatcher(batch_size=2)
    assert (m.model_name, m.device, m.embedding_dim) == ("fake/clip", "cpu", 3)
    assert fake_clip == [2]  # TORCH_NUM_THREADS honoured

    images = [Image.new("RGB", (4, 4), c) for c in ("red", "green", "blue")]
    vecs = m.embed_images(images)
    assert vecs.shape == (3, 3) and np.allclose(np.linalg.norm(vecs, axis=1), 1.0)
    assert sum(1 for c in FakeClipProcessor.calls if c["images"] is not None) == 2  # batches of 2

    txt = m.embed_texts(["mapo tofu", "pad thai"], template="menu")
    assert txt.shape == (2, 3) and np.allclose(np.linalg.norm(txt, axis=1), 1.0)
    assert FakeClipProcessor.calls[-1]["text"][0] == "a photo of the dish mapo tofu served at a restaurant."
    m.embed_texts(["noodles"], template="{} with chopsticks")  # custom template string
    assert FakeClipProcessor.calls[-1]["text"] == ["noodles with chopsticks"]

    assert m.embed_images([]).shape == (0, 3) and m.embed_texts([]).shape == (0, 3)
    ranked = m.rank(images[0], ["aaaa", "b"])
    assert {r["name"] for r in ranked} == {"aaaa", "b"} and abs(sum(r["score"] for r in ranked) - 1) < 1e-6
    assert m.rank(images[0], []) == []


def test_clip_matcher_explicit_model_and_device(fake_clip):
    m = clip_matcher.ClipMatcher("other/clip", device="cuda:1")
    assert m.model_name == "other/clip" and m.device == "cuda:1" and m.model.device == "cuda:1"


# --- ocr -------------------------------------------------------------------------------------------

def test_ocr_line_geometry_and_to_dict():
    line = OcrLine("Mapo Tofu", np.float32(0.912345), [[10.04, 20.06], [50, 18], [50, 40], [9, 41]])
    assert line.top == 18 and line.left == 9
    d = line.to_dict()
    assert d == {"text": "Mapo Tofu", "confidence": 0.9123, "bbox": [[10.0, 20.1], [50.0, 18.0], [50.0, 40.0], [9.0, 41.0]]}


def test_sort_reading_order_rows_then_columns():
    lines = [
        OcrLine("price", 1, _box(300, 101, 340, 121)),   # same row as "dish", slightly lower
        OcrLine("title", 1, _box(100, 10, 300, 30)),
        OcrLine("dish", 1, _box(20, 100, 120, 120)),
        OcrLine("footer", 1, _box(50, 300, 200, 320)),
    ]
    assert [l.text for l in ocr._sort_reading_order(lines)] == ["title", "dish", "price", "footer"]
    assert ocr._sort_reading_order([]) == []


def _fake_paddle(monkeypatch, v3: bool = True, fail: bool = False, result_as_object: bool = False):
    created = []

    class Result:
        def __init__(self, data):
            self.json = {"res": data}

    class PaddleOCR:
        def __init__(self, **kwargs):
            if fail:
                raise RuntimeError("paddle wheels missing")
            if not v3 and "text_detection_model_name" in kwargs:
                raise TypeError("unexpected keyword argument")
            created.append(kwargs)

        def predict(self, arr):
            assert arr.ndim == 3 and arr.shape[2] == 3
            data = {"rec_texts": ["Spring Rolls 6.50", "MENU"], "rec_scores": [0.9, 0.99],
                    "rec_polys": [np.array(_box(10, 80, 200, 100)), np.array(_box(50, 10, 150, 40))]}
            return [Result(data) if result_as_object else data]

        def ocr(self, arr, cls=False):
            return [[(_box(10, 80, 200, 100), ("Spring Rolls 6.50", 0.9)), (_box(50, 10, 150, 40), ("MENU", 0.99))], None]

    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=PaddleOCR))
    return created


@pytest.mark.parametrize("v3,as_object", [(True, False), (True, True), (False, False)])
def test_paddle_engine_parses_both_api_versions(monkeypatch, v3, as_object):
    created = _fake_paddle(monkeypatch, v3=v3, result_as_object=as_object)
    monkeypatch.setenv("PADDLE_DET_MODEL", "tiny_det")
    engine = ocr.PaddleOcrEngine()
    assert engine._v3 is v3 and len(created) == 1
    if v3:
        assert created[0]["text_detection_model_name"] == "tiny_det" and created[0]["enable_mkldnn"] is False
    else:
        assert created[0] == {"lang": "en", "use_angle_cls": False, "show_log": False}
    lines = engine.read(Image.new("L", (64, 32), 255))
    assert [l.text for l in lines] == ["MENU", "Spring Rolls 6.50"]  # sorted top to bottom
    assert lines[1].bbox[0] == [10.0, 80.0] and lines[1].confidence == pytest.approx(0.9)


def _fake_tesseract(monkeypatch):
    data = {
        "text": ["Kung", "Pao", "", "noise", "Chicken", "12.00", "MENU"],
        "conf": ["96", "90", "-1", "-1", "93", "88", "99"],
        "block_num": [1, 1, 1, 1, 1, 1, 1], "par_num": [1, 1, 1, 1, 1, 1, 1],
        "line_num": [2, 2, 2, 2, 2, 3, 1],
        "left": [10, 60, 0, 0, 100, 300, 40], "top": [50, 52, 0, 0, 50, 90, 5],
        "width": [40, 30, 0, 0, 60, 50, 80], "height": [20, 18, 0, 0, 20, 20, 25],
    }
    seen = {}

    def image_to_data(image, lang, output_type, config):
        seen.update(lang=lang, mode=image.mode, output_type=output_type, config=config)
        return data

    mod = types.SimpleNamespace(get_tesseract_version=lambda: "5.3.0", image_to_data=image_to_data,
                                Output=types.SimpleNamespace(DICT="dict"))
    monkeypatch.setitem(sys.modules, "pytesseract", mod)
    return seen


def test_tesseract_engine_groups_words_into_lines(monkeypatch):
    seen = _fake_tesseract(monkeypatch)
    engine = ocr.TesseractOcrEngine()
    lines = engine.read(Image.new("L", (400, 120), 255))
    assert seen == {"lang": "eng", "mode": "RGB", "output_type": "dict", "config": "--psm 6"}
    assert [l.text for l in lines] == ["MENU", "Kung Pao Chicken", "12.00"]
    kpc = lines[1]
    assert kpc.bbox == _box(10, 50, 160, 70)
    assert kpc.confidence == pytest.approx((96 + 90 + 93) / 3 / 100)


def test_get_ocr_engine_selection_and_fallback(monkeypatch):
    _fake_tesseract(monkeypatch)
    _fake_paddle(monkeypatch)
    monkeypatch.delenv("OCR_ENGINE", raising=False)
    assert ocr.get_ocr_engine().name == "paddleocr"  # default
    assert ocr.get_ocr_engine("PaddleOCR").name == "paddleocr"
    assert ocr.get_ocr_engine("tesseract").name == "tesseract"
    monkeypatch.setenv("OCR_ENGINE", "tesseract")
    assert ocr.get_ocr_engine().name == "tesseract"

    _fake_paddle(monkeypatch, fail=True)
    assert ocr.get_ocr_engine("paddle").name == "tesseract"  # graceful fallback
    with pytest.raises(ValueError, match="Unknown OCR_ENGINE"):
        ocr.get_ocr_engine("easyocr")


# --- menu_parser -------------------------------------------------------------------------------

def test_rule_parser_rejects_edge_cases():
    p = RuleBasedMenuParser(max_words=4)
    assert not p._is_dish_line("")
    assert not p._is_dish_line("12 34 56 78")            # too few letters
    assert not p._is_dish_line("Abc 1234567")             # letters ratio too low
    assert not p._is_dish_line("Desserts:")               # section header
    assert not p._is_dish_line("Slow Braised Beef With Rice Noodles")  # too long for max_words=4
    assert not p._is_dish_line("braised beef")            # lower-case description
    assert not p._is_dish_line("Beef, rice, greens")      # comma list
    assert not p._is_dish_line("Served hot.")             # sentence
    assert not p._is_dish_line("SALAD")                   # upper-case header variant
    assert p._is_dish_line("Mapo Tofu")
    names = p.extract(["Golden Dragon", "1. Mapo Tofu $9.50", "- MAPO TOFU 9.50", "Harbor Grill & Bar", "Pad Thai"])
    assert names == ["Mapo Tofu", "Pad Thai"]


class FakeTokenizer:
    def __init__(self, reply: str):
        self.reply = reply
        self.messages = None

    def apply_chat_template(self, messages, add_generation_prompt, return_tensors):
        self.messages = messages
        return np.zeros((1, 5), dtype=np.int64)

    def decode(self, tokens, skip_special_tokens):
        assert list(tokens) == [7, 7, 7]  # only the generated continuation is decoded
        return self.reply


class FakeLm:
    def __init__(self):
        self.kwargs = None

    def eval(self):
        return self

    def generate(self, ids, **kwargs):
        self.kwargs = kwargs
        return np.concatenate([ids, np.full((1, 3), 7)], axis=1)


@pytest.fixture
def fake_llm(monkeypatch, fake_torch):
    reply = ("- Mapo Tofu ..... $12.00\n1. Kung Pao Chicken\nMains\nmapo tofu\nok\n"
             + "X" * 61 + "\n* Dan Dan Noodles 9.50\n")
    tok, lm = FakeTokenizer(reply), FakeLm()
    loaded = {}

    def tok_loader(name):
        loaded["tokenizer"] = name
        return tok

    def lm_loader(name, torch_dtype):
        loaded["model"], loaded["dtype"] = name, torch_dtype
        return lm

    transformers = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=tok_loader),
                                         AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lm_loader))
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    return {"tok": tok, "lm": lm, "loaded": loaded}


def test_llm_parser_cleans_model_output(fake_llm, monkeypatch):
    monkeypatch.setenv("LLM_PARSER_MODEL", "fake/qwen")
    parser = LlmMenuParser(max_new_tokens=32)
    assert fake_llm["loaded"] == {"tokenizer": "fake/qwen", "model": "fake/qwen", "dtype": "float32"}
    names = parser.extract(["GOLDEN DRAGON", "  ", "Mapo Tofu 12.00", "Kung Pao Chicken 14.00"])
    # bullets/prices stripped, headers, duplicates, too-short and too-long lines dropped
    assert names == ["Mapo Tofu", "Kung Pao Chicken", "Dan Dan Noodles"]
    assert fake_llm["lm"].kwargs == {"max_new_tokens": 32, "do_sample": False}
    prompt = fake_llm["tok"].messages[1]["content"]
    assert "GOLDEN DRAGON\nMapo Tofu 12.00\nKung Pao Chicken 14.00" in prompt


def test_get_menu_parser_selection(fake_llm, monkeypatch):
    monkeypatch.delenv("MENU_PARSER", raising=False)
    monkeypatch.delenv("LLM_PARSER_MODEL", raising=False)
    assert isinstance(get_menu_parser(), RuleBasedMenuParser)
    monkeypatch.setenv("MENU_PARSER", "LLM")
    p = get_menu_parser()
    assert isinstance(p, LlmMenuParser) and p.model_name == "Qwen/Qwen2.5-0.5B-Instruct"
    with pytest.raises(ValueError, match="Unknown MENU_PARSER"):
        get_menu_parser("gpt")


def test_get_menu_parser_falls_back_when_llm_cannot_load(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch -> ImportError
    assert isinstance(menu_parser.get_menu_parser("llm"), RuleBasedMenuParser)
