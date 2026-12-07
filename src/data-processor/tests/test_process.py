"""Unit tests for the data-processor.

``main`` runs end to end on a tiny raw snapshot written by the test (Pillow JPEGs, records.jsonl
and a manifest, laid out exactly like the data-collector's output under DATA_DIR=tmp_path).
No OCR engine or language model is loaded: ``process.get_ocr_engine`` is monkeypatched to a fake
engine that "reads" each rendered menu by returning the menu's own ground-truth text
(``synth_menu.menu_lines``) as ``OcrLine``s, and the optional LLM parser branch uses a fake
``get_menu_parser``. Everything is offline, CPU-only and deterministic.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

import process
from dishmatch_core import synth_menu, versioning
from dishmatch_core.ocr import OcrLine

DISHES = ["Kung Pao Chicken", "Mapo Tofu", "Dan Dan Noodles", "Char Siu Pork", "Mapo Tofu", "Spring Rolls"]


class FakeOcr:
    """Returns the menu's ideal text lines, located through the PNG's sibling ground-truth JSON."""

    name = "fake-ocr"

    def __init__(self):
        self.calls = 0

    def read(self, image: Image.Image) -> list[OcrLine]:
        self.calls += 1
        truth = json.loads(Path(image.filename).with_suffix(".json").read_text(encoding="utf-8"))
        spec = synth_menu.MenuSpec(truth["menu_id"], truth["restaurant"], truth["sections"], truth["style"])
        return [OcrLine(text, 0.95, [[10, 30 * i], [200, 30 * i], [200, 30 * i + 20], [10, 30 * i + 20]])
                for i, text in enumerate(synth_menu.menu_lines(spec))]


class FakeLlmParser:
    name = "llm"

    def extract(self, lines: list[str]) -> list[str]:
        return [l.split(" $")[0] for l in lines if "$" in l]


def write_raw_snapshot(raw: Path, dishes: list[str] = DISHES) -> None:
    (raw / "images").mkdir(parents=True)
    records = []
    for i, dish in enumerate(dishes):
        image_id = f"img_{i:04d}"
        Image.new("RGB", (64 + 8 * i, 48), (30 * i, 120, 200 - 30 * i)).save(raw / "images" / f"{image_id}.jpg")
        records.append({"id": image_id, "file": f"images/{image_id}.jpg", "source_file": f"{i}.jpg",
                        "caption": dish.lower(), "dish_name": dish})
    (raw / "records.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n\n", encoding="utf-8")
    files = versioning.hash_files([raw / r["file"] for r in records] + [raw / "records.jsonl"], raw)
    versioning.write_manifest(raw / "manifest.json", {"config_hash": "raw123", "dataset": "test/dataset",
                                                      "archive_sha256": "abc", "files": files})


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DATA_VERSION", "vtest")
    monkeypatch.setenv("DISHES_PER_MENU", "3")
    monkeypatch.setenv("IMAGE_SIZE", "32")
    for var in ("SEED", "OCR_ENGINE", "MENU_PARSER", "RUN_LLM_PARSER_EXPERIMENT", "FORCE"):
        monkeypatch.delenv(var, raising=False)
    write_raw_snapshot(tmp_path / "raw" / "vtest")
    fake = FakeOcr()
    engines = []

    def fake_get_ocr_engine(name=None):
        engines.append(name)
        return fake

    monkeypatch.setattr(process, "get_ocr_engine", fake_get_ocr_engine)
    return {"root": tmp_path, "out": tmp_path / "processed" / "vtest", "ocr": fake, "engines": engines}


def test_preprocess_image_center_crops_to_square(tmp_path):
    src, dst = tmp_path / "in.jpg", tmp_path / "out.jpg"
    Image.new("RGB", (120, 60), "red").save(src)
    process.preprocess_image(src, dst, 40)
    with Image.open(dst) as im:
        assert im.size == (40, 40) and im.mode == "RGB" and im.format == "JPEG"


def test_main_end_to_end(env):
    process.main()
    out = env["out"]
    assert env["engines"] == ["paddle"]  # default engine name passed through

    images = sorted(p.name for p in (out / "images224").iterdir())
    assert images == [f"img_{i:04d}.jpg" for i in range(len(DISHES))]
    with Image.open(out / "images224" / "img_0000.jpg") as im:
        assert im.size == (32, 32)

    # 6 records, 3 per menu, duplicate "Mapo Tofu" never on the same menu
    menus = sorted((out / "menus").glob("*.json"))
    assert len(menus) >= 2 and len(menus) == len(list((out / "menus").glob("*.png")))
    covered = []
    for p in menus:
        truth = json.loads(p.read_text(encoding="utf-8"))
        names = [it["dish_name"].lower() for it in truth["items"]]
        assert len(names) == len(set(names)) and len(names) <= 3
        covered += [it["image_id"] for it in truth["items"]]
        ocr = json.loads((out / "ocr" / p.name).read_text(encoding="utf-8"))
        assert ocr["engine"] == "fake-ocr" and ocr["lines"][0]["confidence"] == 0.95
        dishes = json.loads((out / "dishes" / p.name).read_text(encoding="utf-8"))
        assert dishes["primary_parser"] == "rules" and set(dishes["parsers"]) == {"rules"}
        # perfect "OCR" text -> the rule parser recovers every dish name
        assert dishes["parsers"]["rules"]["recall"] == 1.0
        assert dishes["dish_names"] == dishes["parsers"]["rules"]["dish_names"]
    assert sorted(covered) == [f"img_{i:04d}" for i in range(len(DISHES))]
    assert env["ocr"].calls == len(menus)

    samples = [json.loads(l) for l in (out / "eval_samples.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(samples) == len(DISHES) and all(s["split"] == "eval" for s in samples)
    assert all((out / s["image_path"]).is_file() for s in samples)

    manifest = versioning.read_manifest(out / "manifest.json")
    assert manifest["ocr_engine_used"] == "fake-ocr" and manifest["n_images"] == len(DISHES)
    assert manifest["n_menus"] == len(menus)
    assert manifest["upstream"]["dataset"] == "test/dataset"
    raw_manifest = versioning.read_manifest(env["root"] / "raw" / "vtest" / "manifest.json")
    assert manifest["upstream_fingerprint"] == versioning.content_fingerprint(raw_manifest)
    extraction = manifest["metrics"]["extraction"]
    assert extraction["rules"]["mean_recall"] == 1.0
    assert extraction["rules_on_perfect_ocr"]["mean_recall"] == 1.0
    assert "manifest.json" not in manifest["files"] and "eval_samples.jsonl" in manifest["files"]


def test_main_skips_when_current_and_force_reruns(env, monkeypatch):
    process.main()
    marker = env["out"] / "marker.txt"
    marker.write_text("x")
    process.main()  # up to date -> untouched
    assert marker.exists() and env["ocr"].calls > 0
    calls = env["ocr"].calls

    monkeypatch.setenv("FORCE", "TRUE")
    process.main()
    assert not marker.exists()
    assert env["ocr"].calls == 2 * calls


def test_main_with_llm_parser_primary(env, monkeypatch):
    requested = []

    def fake_get_menu_parser(name=None):
        requested.append(name)
        return FakeLlmParser()

    monkeypatch.setattr(process, "get_menu_parser", fake_get_menu_parser)
    monkeypatch.setenv("MENU_PARSER", "llm")
    process.main()
    assert requested == ["llm"]

    out = env["out"]
    for p in (out / "dishes").glob("*.json"):
        dishes = json.loads(p.read_text(encoding="utf-8"))
        assert dishes["primary_parser"] == "llm" and set(dishes["parsers"]) == {"rules", "llm"}
        assert dishes["dish_names"] == dishes["parsers"]["llm"]["dish_names"]
    manifest = versioning.read_manifest(out / "manifest.json")
    assert set(manifest["metrics"]["extraction"]) == {"rules", "llm", "rules_on_perfect_ocr"}
    assert manifest["menu_parser"] == "llm"


def test_main_llm_experiment_keeps_rules_primary(env, monkeypatch):
    monkeypatch.setattr(process, "get_menu_parser", lambda name=None: FakeLlmParser())
    monkeypatch.setenv("RUN_LLM_PARSER_EXPERIMENT", "true")
    monkeypatch.setenv("MENU_PARSER", "rules")
    process.main()
    dishes = json.loads(next((env["out"] / "dishes").glob("*.json")).read_text(encoding="utf-8"))
    assert dishes["primary_parser"] == "rules" and "llm" in dishes["parsers"]


def test_main_requires_raw_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DATA_VERSION", "missing")
    with pytest.raises(FileNotFoundError, match="Run the upstream stage"):
        process.main()
