"""Unit tests for the data-collector.

The caption helpers are pure functions. ``ensure_dataset`` and ``main`` run end to end against a
tiny archive built in the test (a few Pillow JPEGs in a tar.gz), with DATA_DIR pointed at
``tmp_path``. The download branch is covered by monkeypatching ``urllib.request.urlretrieve`` to
copy the local archive instead of reaching the Hub, so every test is offline and deterministic.
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest
from PIL import Image

import collect
from dishmatch_core import versioning

NAMES = [
    "easy-kung-pao-chicken-recipe.jpg",
    "mapo-tofu-2.jpg",
    "authentic-dan-dan-noodles.jpg",
    "homemade-char-siu-pork.jpg",
]


def _jpeg_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), color).save(buf, format="JPEG")
    return buf.getvalue()


def _add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def make_archive(path: Path, names: list[str] = NAMES, evil: bool = False) -> Path:
    """tar.gz with nested JPEGs, a non-JPEG file, a directory and (optionally) a traversal entry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        d = tarfile.TarInfo("chinese_foods")
        d.type = tarfile.DIRTYPE
        tar.addfile(d)
        for i, name in enumerate(names):
            _add(tar, f"chinese_foods/{name}", _jpeg_bytes((40 * i, 100, 200 - 40 * i)))
        _add(tar, "chinese_foods/README.txt", b"not an image")
        if evil:
            _add(tar, "../escape.jpg", _jpeg_bytes((1, 2, 3)))
    return path


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DATA_VERSION", "vtest")
    for var in ("DATASET_DIR", "DATASET_ARCHIVE", "MAX_IMAGES", "SEED", "FORCE"):
        monkeypatch.delenv(var, raising=False)
    return tmp_path


# --- pure helpers ------------------------------------------------------------------------------

def test_caption_from_filename_strips_numbers_and_dashes():
    assert collect.caption_from_filename("mapo-tofu-2.jpg") == "mapo tofu"
    assert collect.caption_from_filename("3-cup-chicken.jpg") == "cup chicken"
    assert collect.caption_from_filename("beef-12-noodle-soup.jpg") == "beef noodle soup"
    assert collect.caption_from_filename("dir/kung-pao--chicken.jpg") == "kung pao chicken"


def test_dish_name_from_caption_drops_recipe_words_and_title_cases():
    assert collect.dish_name_from_caption("easy kung pao chicken recipe") == "Kung Pao Chicken"
    assert collect.dish_name_from_caption("beef with broccoli and rice") == "Beef with Broccoli and Rice"
    # every word is a drop word -> fall back to the raw caption words
    assert collect.dish_name_from_caption("the best recipe") == "The Best Recipe"
    assert collect.dish_name_from_caption("a b c d e f g h", max_words=3) == "A B C"


# --- ensure_dataset ----------------------------------------------------------------------------

def test_ensure_dataset_uses_existing_folder(tmp_path):
    images = tmp_path / "ds" / "chinese_foods"
    images.mkdir(parents=True)
    (images / "x.jpg").write_bytes(_jpeg_bytes((0, 0, 0)))
    missing_archive = tmp_path / "nope.tar.gz"
    assert collect.ensure_dataset(tmp_path / "ds", missing_archive) == images
    assert not missing_archive.exists()  # nothing downloaded


def test_ensure_dataset_extracts_and_refuses_traversal(tmp_path):
    archive = make_archive(tmp_path / "a.tar.gz", evil=True)
    images = collect.ensure_dataset(tmp_path / "ds", archive)
    got = sorted(p.name for p in images.iterdir())
    assert got == sorted(NAMES)  # flattened, README skipped, ../escape.jpg refused
    assert not (tmp_path / "escape.jpg").exists()
    assert not (tmp_path / "ds" / "escape.jpg").exists()


def test_ensure_dataset_downloads_when_archive_missing(tmp_path, monkeypatch):
    source = make_archive(tmp_path / "source" / "src.tar.gz")
    calls = []

    def fake_urlretrieve(url, dest):
        calls.append(url)
        Path(dest).write_bytes(source.read_bytes())

    monkeypatch.setattr(collect.urllib.request, "urlretrieve", fake_urlretrieve)
    archive = tmp_path / "dl" / "nested" / "archive.tar.gz"
    images = collect.ensure_dataset(tmp_path / "ds", archive)
    assert calls == [collect.DATASET_URL]
    assert archive.exists()
    assert len(list(images.glob("*.jpg"))) == len(NAMES)


# --- main ----------------------------------------------------------------------------------------

def test_main_builds_versioned_snapshot(data_dir):
    archive = make_archive(data_dir / "chinese_food_caption.tar.gz")
    collect.main()

    out = data_dir / "raw" / "vtest"
    records = [json.loads(l) for l in (out / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in records] == ["img_0000", "img_0001", "img_0002", "img_0003"]
    by_source = {r["source_file"]: r for r in records}
    assert by_source["easy-kung-pao-chicken-recipe.jpg"]["dish_name"] == "Kung Pao Chicken"
    assert by_source["mapo-tofu-2.jpg"]["caption"] == "mapo tofu"
    for r in records:
        assert (out / r["file"]).is_file()

    manifest = versioning.read_manifest(out / "manifest.json")
    assert manifest["n_images"] == 4 and manifest["n_unique_dish_names"] == 4
    assert manifest["archive_sha256"] == versioning.sha256_file(archive)
    assert manifest["data_version"] == "vtest" and manifest["dataset"] == collect.DATASET_ID
    assert set(manifest["files"]) == {r["file"] for r in records} | {"records.jsonl"}
    assert manifest["files"]["records.jsonl"] == versioning.sha256_file(out / "records.jsonl")


def test_main_skips_when_up_to_date_and_force_redoes(data_dir, monkeypatch):
    make_archive(data_dir / "chinese_food_caption.tar.gz")
    collect.main()
    manifest_path = data_dir / "raw" / "vtest" / "manifest.json"
    stamp = data_dir / "raw" / "vtest" / "marker.txt"
    stamp.write_text("left alone when skipping")

    collect.main()  # same config -> skip
    assert stamp.exists()

    monkeypatch.setenv("FORCE", "true")
    collect.main()  # forced -> snapshot rebuilt from scratch
    assert not stamp.exists()
    assert versioning.read_manifest(manifest_path)["n_images"] == 4


def test_main_max_images_samples_and_no_archive(data_dir, monkeypatch):
    # Dataset folder given directly, archive absent: archive_sha256 is recorded as None.
    images = data_dir / "custom" / "chinese_foods"
    images.mkdir(parents=True)
    for i, name in enumerate(NAMES):
        (images / name).write_bytes(_jpeg_bytes((10 * i, 10, 10)))
    monkeypatch.setenv("DATASET_DIR", str(data_dir / "custom"))
    monkeypatch.setenv("DATASET_ARCHIVE", str(data_dir / "missing.tar.gz"))
    monkeypatch.setenv("MAX_IMAGES", "2")
    collect.main()

    manifest = versioning.read_manifest(data_dir / "raw" / "vtest" / "manifest.json")
    assert manifest["n_images"] == 2 and manifest["max_images"] == 2
    assert manifest["archive_sha256"] is None


def test_main_fails_without_jpegs(data_dir, monkeypatch):
    archive = data_dir / "empty.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        _add(tar, "chinese_foods/notes.txt", b"nothing here")
    monkeypatch.setenv("DATASET_ARCHIVE", str(archive))
    with pytest.raises(SystemExit, match="No .jpg files"):
        collect.main()
