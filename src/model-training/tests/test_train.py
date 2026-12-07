"""Unit tests for train.py (zero-shot CLIP experiment grid + ChromaDB indexing).

No CLIP weights are loaded: ``train.ClipMatcher`` is replaced by a fake whose image and text
embeddings are deterministic unit vectors (an image is embedded from its colour, a text from a
CRC of the string). ``rank_from_embeddings`` is the real static method, so the ranking and
metric code paths are exercised for real. ChromaDB is replaced through ``train.get_chroma_client``
(a fake client for the success path, a raising function for the failure path) or skipped with
SKIP_CHROMA. ``main`` runs end to end on a tiny processed snapshot written under DATA_DIR=tmp_path.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import train
from dishmatch_core import versioning
from dishmatch_core.clip_matcher import ClipMatcher

DIM = 8
MENUS = {
    "menu_000": ["Kung Pao Chicken", "Mapo Tofu", "Spring Rolls"],
    "menu_001": ["Char Siu Pork", "Dan Dan Noodles"],
}
# OCR candidates: menu_000 lost "Spring Rolls"; menu_001's OCR found nothing.
OCR = {"menu_000": ["Kung Pao Chicken", "Mapo Tofu"], "menu_001": []}


def _unit(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)
    return v / np.linalg.norm(v)


class FakeMatcher:
    instances: list["FakeMatcher"] = []
    rank_from_embeddings = staticmethod(ClipMatcher.rank_from_embeddings)

    def __init__(self, model_name=None, device=None, batch_size=16):
        self.model_name = model_name
        self.text_calls = 0
        FakeMatcher.instances.append(self)

    def embed_images(self, images):
        return np.stack([_unit(sum(im.convert("RGB").getpixel((0, 0)))) for im in images])

    def embed_texts(self, texts, template="food"):
        self.text_calls += 1
        return np.stack([_unit(zlib.crc32(f"{self.model_name}|{template}|{t}".encode())) for t in texts])


class FakeCollection:
    def __init__(self):
        self.rows = []

    def add(self, ids, embeddings, metadatas):
        assert len(ids) == len(embeddings) == len(metadatas)
        self.rows += list(zip(ids, embeddings, metadatas))

    def count(self):
        return len(self.rows)


class FakeChroma:
    def __init__(self):
        self.deleted, self.created = [], {}

    def delete_collection(self, name):
        self.deleted.append(name)
        raise ValueError("collection does not exist")

    def create_collection(self, name, metadata):
        self.created[name] = (metadata, FakeCollection())
        return self.created[name][1]


def write_processed(root: Path) -> None:
    (root / "images224").mkdir(parents=True)
    (root / "menus").mkdir()
    (root / "dishes").mkdir()
    samples, n = [], 0
    for mid, names in MENUS.items():
        (root / "menus" / f"{mid}.json").write_text(json.dumps({"menu_id": mid, "dish_names": names}), encoding="utf-8")
        (root / "dishes" / f"{mid}.json").write_text(json.dumps({"dish_names": OCR[mid]}), encoding="utf-8")
        for name in names:
            image_id = f"img_{n:04d}"
            Image.new("RGB", (16, 16), (20 * n, 5 * n, 7)).save(root / "images224" / f"{image_id}.jpg")
            samples.append({"image_id": image_id, "image_path": f"images224/{image_id}.jpg", "menu_id": mid,
                            "dish_name": name, "caption": name.lower(), "split": "eval"})
            n += 1
    (root / "eval_samples.jsonl").write_text("\n".join(json.dumps(s) for s in samples) + "\n", encoding="utf-8")
    versioning.write_manifest(root / "manifest.json", {
        "config_hash": "proc1", "files": {"eval_samples.jsonl": "x"}, "ocr_engine_used": "fake-ocr",
        "menu_parser": "rules", "n_images": n, "n_menus": len(MENUS),
        "metrics": {"extraction": {"rules": {"mean_recall": 0.8}}}})


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DATA_VERSION", "vtest")
    monkeypatch.setenv("MODEL_VERSION", "mtest")
    monkeypatch.setenv("CLIP_MODELS", "org/clip-a, org/clip-b")
    monkeypatch.setenv("PRIMARY_CLIP_MODEL", "org/clip-a")
    monkeypatch.setenv("PROMPT_TEMPLATES", "plain,food")
    for var in ("MAX_EVAL_SAMPLES", "FORCE", "SKIP_CHROMA"):
        monkeypatch.delenv(var, raising=False)
    write_processed(tmp_path / "processed" / "vtest")
    FakeMatcher.instances = []
    monkeypatch.setattr(train, "ClipMatcher", FakeMatcher)
    chroma = FakeChroma()
    monkeypatch.setattr(train, "get_chroma_client", lambda: chroma)
    return {"processed": tmp_path / "processed" / "vtest", "out": tmp_path / "models" / "mtest", "chroma": chroma}


def test_load_samples_and_candidates(env):
    samples = train.load_samples(env["processed"])
    assert len(samples) == 5 and samples[0]["menu_id"] == "menu_000"
    cands = train.load_candidates(env["processed"], {"menu_000", "menu_001"})
    assert cands["menu_000"] == {"oracle": MENUS["menu_000"], "ocr": OCR["menu_000"]}
    assert cands["menu_001"]["ocr"] == []


def test_evaluate_menu_ranking_with_aligned_embeddings():
    """Text vectors equal to the image vectors -> every sample ranks its own dish first."""

    class Aligned(FakeMatcher):
        def embed_texts(self, texts, template="food"):
            self.text_calls += 1
            return np.stack([_unit(i) for i in range(len(texts))])

    samples = [{"image_id": f"i{i}", "menu_id": "m", "dish_name": n} for i, n in enumerate(["Aa Bb", "Cc Dd", "Ee Ff"])]
    samples.append({"image_id": "i3", "menu_id": "empty", "dish_name": "Gg"})
    cands = {"m": {"oracle": ["Aa Bb", "Cc Dd", "Ee Ff"]}, "empty": {"oracle": []}}
    img = np.stack([_unit(0), _unit(1), _unit(2), _unit(9)])
    matcher = Aligned("x")
    res = train.evaluate_menu_ranking(matcher, img, samples, cands, "oracle", "plain")
    assert res["n"] == 4 and res["top1_acc"] == 0.75 and res["not_in_candidates"] == 1
    assert matcher.text_calls == 1  # text embeddings cached per menu
    assert len(res["examples"]) == 3 and res["examples"][0]["rank"] == 1
    assert res["examples"][0]["top3"][0]["name"] == "Aa Bb"


def test_evaluate_global_retrieval_perfect_alignment():
    class Aligned(FakeMatcher):
        def embed_texts(self, texts, template="food"):
            return np.stack([_unit(i) for i in range(len(texts))])

    samples = [{"dish_name": n} for n in ("a", "b", "c", "d")]
    img = np.stack([_unit(i) for i in range(4)])
    out = train.evaluate_global_retrieval(Aligned("x"), img, samples, "plain")
    assert out["top1_acc"] == 1.0 and out["mrr"] == 1.0 and "not_in_candidates" not in out
    assert set(out) == {"n", "top1_acc", "top5_acc", "top10_acc", "mrr"}


def test_main_runs_grid_and_indexes_chroma(env):
    train.main()
    out = env["out"]
    assert [m.model_name for m in FakeMatcher.instances] == ["org/clip-a", "org/clip-b"]

    log = json.loads((out / "experiment_log.json").read_text(encoding="utf-8"))
    runs = log["runs"]
    assert len(runs) == 2 * 2 * 2  # models x templates x candidate sources
    assert {(r["model"], r["prompt_template"], r["candidates"]) for r in runs} == {
        (m, t, c) for m in ("org/clip-a", "org/clip-b") for t in ("plain", "food") for c in ("oracle", "ocr")}
    for r in runs:
        assert r["n_samples"] == 5
        expected_missing = 0 if r["candidates"] == "oracle" else 3  # Spring Rolls + both menu_001 dishes
        assert r["truth_missing_from_candidates"] == expected_missing
    assert log["best_primary"]["model"] == "org/clip-a" and log["best_primary"]["candidates"] == "ocr"
    assert log["data_lineage"]["ocr_engine_used"] == "fake-ocr"

    name = "dish-images-vtest-org-clip-a"
    assert log["chroma"] == {"indexed": True, "collection": name, "count": 5}
    assert env["chroma"].deleted == [name]
    metadata, col = env["chroma"].created[name]
    assert metadata["hnsw:space"] == "cosine" and metadata["model"] == "org/clip-a"
    assert [row[0] for row in col.rows] == [f"img_{i:04d}" for i in range(5)]
    assert col.rows[0][2]["dish_name"] == "Kung Pao Chicken"

    emb = np.load(out / "embeddings" / "org__clip-a.npz")
    assert emb["vectors"].shape == (5, DIM) and list(emb["ids"]) == [f"img_{i:04d}" for i in range(5)]
    assert (out / "embeddings" / "org__clip-b.npz").exists()

    card = json.loads((out / "model_card.json").read_text(encoding="utf-8"))
    assert card["model"] == "org/clip-a" and card["prompt_template"] in {"plain", "food"}
    assert card["chroma"]["indexed"] is True and card["menu_parser"] == "rules"
    assert all(k.startswith(("menu_", "global_")) for k in card["metrics"])

    md = (out / "metrics.md").read_text(encoding="utf-8")
    assert md.startswith("# Baseline experiments") and md.count("| clip-a |") == 4

    manifest = versioning.read_manifest(out / "manifest.json")
    assert {"experiment_log.json", "metrics.md", "model_card.json", "embeddings/org__clip-a.npz"} <= set(manifest["files"])


def test_main_skips_when_current_and_force_reruns(env, monkeypatch):
    monkeypatch.setenv("SKIP_CHROMA", "true")
    train.main()
    assert len(FakeMatcher.instances) == 2
    log = json.loads((env["out"] / "experiment_log.json").read_text(encoding="utf-8"))
    assert log["chroma"] == {"indexed": False}
    assert env["chroma"].created == {}

    train.main()  # up to date: no model is loaded again
    assert len(FakeMatcher.instances) == 2

    monkeypatch.setenv("FORCE", "true")
    train.main()
    assert len(FakeMatcher.instances) == 4


def test_main_chroma_failure_is_recorded(env, monkeypatch):
    def unreachable():
        raise RuntimeError("Could not reach ChromaDB")

    monkeypatch.setattr(train, "get_chroma_client", unreachable)
    monkeypatch.setenv("CLIP_MODELS", "org/clip-a")
    monkeypatch.setenv("MAX_EVAL_SAMPLES", "3")
    train.main()
    log = json.loads((env["out"] / "experiment_log.json").read_text(encoding="utf-8"))
    assert log["chroma"] == {"indexed": False, "error": "Could not reach ChromaDB"}
    assert all(r["n_samples"] == 3 for r in log["runs"]) and len(log["runs"]) == 4


def test_main_requires_processed_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        train.main()
