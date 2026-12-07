"""Unit tests for eval_decision.py (the research script comparing decision models).

The pure helpers (``load_env``, ``build_menus``, ``match_truth``, ``rank_of``) are tested directly.
``SiglipScorer`` runs on real (CPU) torch with a fake ``transformers`` module in ``sys.modules``,
so no weights are downloaded. ``main`` normally talks to live vLLM and d1-server: here the
``api.config`` / ``api.clients.*`` modules it imports are replaced by fakes in ``sys.modules`` and
``eval_decision.ROOT`` points at ``tmp_path``, so the whole report is produced offline.
"""

from __future__ import annotations

import asyncio
import json
import sys
import types
import zlib

import pytest
import torch
from PIL import Image

import eval_decision as ed
from dishmatch_core.schemas import Candidate, MenuDocLLM

DIM = 8


def _cand(cid: str, original: str, english: str | None = None) -> Candidate:
    return Candidate(id=cid, menu_index=0, name_original=original, name_english=english or original,
                     description_visual="a plate of food")


# --- load_env ---------------------------------------------------------------------------------

def test_load_env_reads_dotenv_and_rewrites_docker_hosts(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "# comment line\n"
        "VLLM_URL=http://host.docker.internal:8001/v1  # inline comment\n"
        "D1_URL=http://keep-me:8002\n"
        "NOT_A_PAIR\n"
        "SCORER_URL=http://host.docker.internal:8003\n", encoding="utf-8")
    monkeypatch.setattr(ed, "ROOT", tmp_path)
    monkeypatch.delenv("VLLM_URL", raising=False)
    monkeypatch.delenv("SCORER_URL", raising=False)
    monkeypatch.setenv("D1_URL", "http://already-set:9000")
    ed.load_env()
    assert ed.os.environ["VLLM_URL"] == "http://localhost:8001/v1"
    assert ed.os.environ["SCORER_URL"] == "http://localhost:8003"
    assert ed.os.environ["D1_URL"] == "http://already-set:9000"  # existing env wins


def test_load_env_without_dotenv(tmp_path, monkeypatch):
    monkeypatch.setattr(ed, "ROOT", tmp_path)
    monkeypatch.setenv("D1_URL", "http://host.docker.internal:8002")
    ed.load_env()
    assert ed.os.environ["D1_URL"] == "http://localhost:8002"


# --- data helpers -----------------------------------------------------------------------------

def _records(names: list[str]) -> list[dict]:
    return [{"id": f"img_{i:04d}", "file": f"images/img_{i:04d}.jpg", "dish_name": n} for i, n in enumerate(names)]


def test_build_menus_groups_unique_names_and_reuses_renders(tmp_path):
    recs = _records(["Mapo Tofu", "Kung Pao Chicken", "Mapo Tofu", "Spring Rolls", "Char Siu", "Wonton Soup"])
    menus = ed.build_menus(recs, n_menus=5, per_menu=3, seed=1, out=tmp_path)
    assert len(menus) >= 2
    seen = []
    for m in menus:
        names = [it["dish_name"].lower() for it in m["items"]]
        assert len(names) == len(set(names)) <= 3
        assert (tmp_path / "menus" / f"{m['menu_id']}.png").exists()
        seen += [it["image_id"] for it in m["items"]]
    assert sorted(seen) == [r["id"] for r in recs]

    png = tmp_path / "menus" / "menu_000.png"
    mtime = png.stat().st_mtime_ns
    again = ed.build_menus(recs, n_menus=5, per_menu=3, seed=1, out=tmp_path)
    assert again == menus and png.stat().st_mtime_ns == mtime  # cached render, same truth

    assert len(ed.build_menus(recs, n_menus=1, per_menu=3, seed=1, out=tmp_path)) == 1


def test_match_truth_exact_fuzzy_and_none():
    cands = [_cand("a", "宫保鸡丁", "Kung Pao Chicken"), _cand("b", "Mapo Tofu with Pork"), _cand("c", "Spring Rolls")]
    assert ed.match_truth(cands, "kung pao chicken!") == "a"  # exact on the English name
    assert ed.match_truth(cands, "SPRING ROLLS") == "c"  # exact on the original name
    assert ed.match_truth(cands, "Mapo Tofu Pork") == "b"  # token overlap 3/4 >= 0.6
    assert ed.match_truth(cands, "Mapo Noodles") is None  # overlap too small
    assert ed.match_truth([], "anything") is None


def test_rank_of():
    scores = {"a": 0.1, "b": 0.7, "c": 0.2}
    assert ed.rank_of(scores, "b") == 1 and ed.rank_of(scores, "a") == 3
    assert ed.rank_of(scores, "zzz") is None


# --- SiglipScorer with a fake transformers module ------------------------------------------------

def _vec(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(DIM, generator=g)


class FakeProcessor:
    def __call__(self, images=None, text=None, return_tensors="pt", **kwargs):
        if images is not None:
            return {"pixel_values": torch.tensor([float(sum(images.convert("RGB").getpixel((0, 0))))])}
        return {"input_ids": torch.tensor([zlib.crc32(t.encode()) % 100_000 for t in text])}


class FakeModel:
    def eval(self):
        return self

    def get_image_features(self, pixel_values):
        return torch.stack([_vec(int(v)) for v in pixel_values])

    def get_text_features(self, input_ids):
        return torch.stack([_vec(int(i)) for i in input_ids])


@pytest.fixture
def fake_transformers(monkeypatch):
    loaded = []
    mod = types.ModuleType("transformers")
    mod.AutoModel = types.SimpleNamespace(from_pretrained=lambda mid: loaded.append(mid) or FakeModel())
    mod.AutoProcessor = types.SimpleNamespace(from_pretrained=lambda mid: FakeProcessor())
    monkeypatch.setitem(sys.modules, "transformers", mod)
    return loaded


def test_siglip_scorer_scores_and_caches(fake_transformers):
    sc = ed.SiglipScorer("google/siglip-test")
    assert fake_transformers == ["google/siglip-test"]
    feat = sc.image(Image.new("RGB", (8, 8), (10, 20, 30)))
    assert feat.shape == (1, DIM) and torch.isclose(feat.norm(), torch.tensor(1.0))

    scores = sc.scores(feat, ["Mapo Tofu", "Spring Rolls", "Char Siu"], ["a", "b", "c"])
    assert set(scores) == {"a", "b", "c"} and abs(sum(scores.values()) - 1.0) < 1e-5
    assert len(sc._text_cache) == 1
    sc.scores(feat, ["Mapo Tofu", "Spring Rolls", "Char Siu"], ["a", "b", "c"])
    assert len(sc._text_cache) == 1  # same texts -> cached
    assert list(sc._text_cache)[0][0] == "a photo of mapo tofu, a type of food."


# --- main with fake api clients ----------------------------------------------------------------

DISHES = ["Kung Pao Chicken", "Mapo Tofu", "Spring Rolls", "Char Siu Pork", "Wonton Soup", "Dan Dan Noodles"]
LOST = "Wonton Soup"  # stage 1 "misses" this dish on every menu


class FakeSettings:
    vllm_url, model_api_key, vllm_model = "http://vllm", "", "fake-vlm"
    read_timeout_s, menu_max_tokens, d1_url, decide_timeout_s = 1.0, 100, "http://d1", 1.0
    menu_max_side, dish_max_side = 256, 64


class FakeReader:
    reads = 0

    def __init__(self, *args):
        self.args = args

    async def read_menu(self, jpeg):
        FakeReader.reads += 1
        return MenuDocLLM(menu_language="en", cuisine_hint="Chinese", items=[
            {"name_original": d, "name_english": d, "description_visual": f"a bowl of {d.lower()}"}
            for d in DISHES if d != LOST] + [
            {"name_original": "Jasmine Tea", "name_english": "Jasmine Tea", "description_visual": "tea", "is_food": False}])

    async def judge(self, jpeg, candidates):
        return {cid: 1.0 / (i + 1) for i, (cid, _text) in enumerate(candidates)}


class FakeD1:
    closed = False

    def __init__(self, *args):
        self.args = args

    async def ask(self, state, questions, jpeg):
        ids = [k[len("match_"):] for k in questions if k.startswith("match_")]
        return {**{f"match_{cid}": {"noul": 0.1 * (i + 1)} for i, cid in enumerate(ids)},
                "dish": {"probabilities": {cid: 1.0 / (i + 1) for i, cid in enumerate(ids)}, "choice": ids[0]}}

    async def aclose(self):
        FakeD1.closed = True


@pytest.fixture
def fake_api(monkeypatch):
    mods = {name: types.ModuleType(name) for name in ("api", "api.clients", "api.clients.d1", "api.clients.vllm", "api.config")}
    mods["api.clients.d1"].D1Client = FakeD1
    mods["api.clients.vllm"].VllmMenuReader = FakeReader
    mods["api.config"].Settings = FakeSettings
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    FakeReader.reads, FakeD1.closed = 0, False


def _write_raw(data_dir):
    raw = data_dir / "raw" / "v1"
    (raw / "images").mkdir(parents=True)
    recs = _records(DISHES)
    for i, r in enumerate(recs):
        Image.new("RGB", (40, 30), (30 * i, 60, 90)).save(raw / r["file"])
    (raw / "records.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")


def test_main_end_to_end_with_fakes(tmp_path, monkeypatch, fake_api, fake_transformers, capsys):
    monkeypatch.setattr(ed, "ROOT", tmp_path)
    _write_raw(tmp_path / "data")
    argv = ["eval_decision.py", "--menus", "2", "--per-menu", "3", "--data", str(tmp_path / "data"),
            "--out", str(tmp_path / "eval"), "--siglip", "google/siglip-test", "openai/clip-test"]
    monkeypatch.setattr(sys, "argv", argv)

    assert asyncio.run(ed.main()) == 0
    assert FakeReader.reads == 2 and FakeD1.closed
    printed = capsys.readouterr().out
    assert "2 menus x 3 dishes = 6 samples" in printed and "stage 1: 2 menus read" in printed

    reports = list((tmp_path / "reports" / "v2").glob("decision_comparison_*.json"))
    assert len(reports) == 1
    summary = json.loads(reports[0].read_text())
    assert summary["samples"] == 5 and summary["missing_after_stage1"] == 1 and summary["vlm_model"] == "fake-vlm"
    deciders = {r["decider"]: r for r in summary["rows"]}
    assert set(deciders) == {
        "d1 (choice)", "d1 (yes/no)", "qwen judge (logprobs)",
        "siglip siglip-test [name]", "siglip siglip-test [name+desc]", "siglip siglip-test [oracle names]",
        "clip clip-test [name]", "clip clip-test [name+desc]", "clip clip-test [oracle names]"}
    assert all(r["n"] == 5 and 0.0 <= r["top1"] <= 1.0 for r in summary["rows"])
    assert deciders["siglip siglip-test [name]"]["latency_s"] is not None
    assert deciders["siglip siglip-test [oracle names]"]["latency_s"] is None
    md = reports[0].with_suffix(".md").read_text(encoding="utf-8")
    assert md.startswith("# Decision model comparison") and "| d1 (choice) |" in md

    # Second run: stage 1 comes from the on-disk cache, and the optional deciders can be skipped.
    monkeypatch.setattr(sys, "argv", argv[:-3] + ["--skip-d1", "--skip-qwen"])
    assert asyncio.run(ed.main()) == 0
    assert FakeReader.reads == 2  # nothing re-read
