"""Data-stage tests on tiny synthetic datasets (no real data, no network)."""

from __future__ import annotations

import io
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from finetune_data import dedupe, prepare, shards, sources


def _img(seed: int, fmt: str = "JPEG", size=(160, 120)) -> bytes:
    rng = np.random.default_rng(seed)
    # low-frequency random pattern so perceptual hashes differ between seeds
    small = rng.integers(0, 255, (6, 8, 3), dtype=np.uint8)
    im = Image.fromarray(small).resize(size, Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture()
def datasets(tmp_path: Path) -> Path:
    root = tmp_path / "datasets"
    bd = root / "BD-Food33"
    for c, (folder, prefix) in enumerate([("Alu Vorta", "alu_bhorta"), ("Tea", "tea")]):
        d = bd / folder
        d.mkdir(parents=True)
        for i in range(10):
            (d / f"{prefix}_{i:03d}.jpg").write_bytes(_img(100 * c + i))
        (d / f"{prefix}_010.webp").write_bytes(_img(100 * c + 10, "WEBP"))
        (d / f"{prefix}_011").write_bytes(_img(100 * c + 11, "PNG"))          # no extension
        (d / f"{prefix}_012.jpg").write_bytes(_img(100 * c + 0))               # duplicate of _000
        (d / f"{prefix}_013.jpg").write_bytes(b"not an image")                 # corrupt
    with zipfile.ZipFile(root / "CNFOOD-241.zip", "w") as z:
        z.writestr("class_names.xlsx - Sheet1.csv", "Index,Chinese Name of Dish,English Name of Dish\n0,麻婆豆腐,Mapo Tofu\n")
        for c in (0, 240):
            for i in range(12):
                z.writestr(f"train600x600/{c:03d}/{i}.jpg", _img(1000 + 100 * c + i))
            for i in range(4):
                z.writestr(f"val600x600/{c:03d}/{i}.jpg", _img(5000 + 100 * c + i))
        z.writestr("val600x600/000/dup.jpg", _img(1000 + 3))                   # leak: same as a train photo
    cc = root / "chinese_food_caption" / "chinese_foods"
    cc.mkdir(parents=True)
    for i, name in enumerate(["kung pao chicken", "mapo tofu 2"]):
        (cc / f"{name}.jpg").write_bytes(_img(9000 + i))
    return root


def test_names() -> None:
    assert sources.file_prefix("alu_bhorta_001.jpg") == "alu bhorta"
    assert sources.file_prefix("dal-036.jpg") == "dal"
    assert sources.file_prefix("chomchom_018") == "chomchom"
    assert sources.caption_from_filename("mapo tofu 2.jpg") == "mapo tofu"


def test_duplicate_names_are_rejected() -> None:
    a = sources.ClassInfo("cnfood241", "001", ["shredded chicken"], ["鸡丝"])
    b = sources.ClassInfo("cnfood241", "002", ["shredded chicken"], ["手撕鸡"])
    with pytest.raises(ValueError, match="shredded chicken"):
        sources.check_unique_names([a, b])
    sources.check_unique_names([a, sources.ClassInfo("bd33", "x", ["shredded chicken"])])   # other source: fine


def test_near_duplicate_groups() -> None:
    hs = [0b0, 0b1, 0b1111_1111_1111, 0b0]
    g = dedupe.near_duplicate_groups(hs, max_distance=2)
    assert g[0] == g[1] == g[3] != g[2]
    assert dedupe.exact_groups([5, 6, 5]) == [0, 1, 0]


def test_split_bd_fractions() -> None:
    out = prepare.split_bd(list(range(20)), [0.7, 0.15, 0.15], random.Random(0))
    assert sorted(out) == list(range(20))
    assert list(out.values()).count("test") == 3 and list(out.values()).count("val") == 3


def test_shard_roundtrip(tmp_path: Path) -> None:
    samples = [(f"k{i}", _img(i), {"class_id": i}) for i in range(5)]
    paths = shards.write_shards(samples, tmp_path, "train", shard_size=2)
    assert [p.name for p in paths] == ["train-00000.tar", "train-00001.tar", "train-00002.tar"]
    back = [s for p in paths for s in shards.read_shard(p)]
    assert [(k, m["class_id"]) for k, _, m in back] == [(f"k{i}", i) for i in range(5)]
    # deterministic bytes
    again = shards.write_shards(samples, tmp_path / "again", "train", shard_size=2)
    assert paths[0].read_bytes() == again[0].read_bytes()


def test_prepare_end_to_end(datasets: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = tmp_path / "data"
    for k, v in {"DATASETS_DIR": str(datasets), "DATA_DIR": str(data), "WORKERS": "2", "CN_TRAIN_PER_CLASS": "10",
                 "CN_VAL_PER_CLASS": "2", "CN_TEST_PER_CLASS": "5", "SHARD_SIZE": "10", "MIN_SIDE": "32"}.items():
        monkeypatch.setenv(k, v)
    prepare.main()
    out = data / "finetune" / "v1"
    man = json.loads((out / "manifest.json").read_text())
    classes = json.loads((out / "classes.json").read_text(encoding="utf-8"))

    assert man["n_classes"] == {"bd33": 2, "cnfood241": 2, "ccap": 2}
    alu = next(c for c in classes if c["key"] == "Alu Vorta")
    assert alu["names_en"] == ["alu vorta", "alu bhorta"]
    claypot = next(c for c in classes if c["source"] == "cnfood241" and c["key"] == "240")
    assert claypot["names_en"] == ["claypot rice"] and claypot["note"]
    assert next(c for c in classes if c["key"] == "000")["names_zh"] == ["麻婆豆腐"]

    reasons = [json.loads(l)["reason"] for l in (out / "dropped.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(r.startswith("decode") for r in reasons) == 2          # the two corrupt BD files
    assert reasons.count("bd near-duplicate") == 2                     # _012 copies
    assert any(r.startswith("exact duplicate of a test image") for r in reasons)   # CN train/test leak

    samples = {s: [m for p in sorted((out / "shards").glob(f"{s}-*.tar")) for _, _, m in shards.read_shard(p)]
               for s in ("train", "val", "test")}
    # BD: 12 decodable unique per class -> split 70/15/15 (2 test, 2 val, 8 train)
    assert sum(m["source"] == "bd33" for m in samples["train"]) == 16
    assert sum(m["source"] == "ccap" for m in samples["test"]) == 2
    assert not any(m["source"] == "ccap" for m in samples["train"] + samples["val"])
    hashes = {s: {m["src_sha256"] for m in v} for s, v in samples.items()}
    assert not hashes["train"] & hashes["test"]
    assert man["files"] and all(k.startswith(("shards/", "classes.json")) for k in man["files"])

    # second run with the same config is skipped (manifest unchanged)
    before = (out / "manifest.json").read_text()
    prepare.main()
    assert (out / "manifest.json").read_text() == before
