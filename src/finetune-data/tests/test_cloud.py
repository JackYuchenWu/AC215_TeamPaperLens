"""Cloud entry point and image worker tests: fake GCS client and transfer manager, no network."""

from __future__ import annotations

import io
import json
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from finetune_data import cloud, images, prepare


def _img(seed: int, fmt: str = "JPEG", size=(160, 120), mode: str = "RGB") -> bytes:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (6, 8, 3), dtype=np.uint8)
    im = Image.fromarray(small).resize(size, Image.BICUBIC).convert(mode)
    buf = io.BytesIO()
    im.save(buf, format=fmt)
    return buf.getvalue()


# --- images ----------------------------------------------------------------------------------------

def test_process_resizes_and_hashes() -> None:
    out = images.process(_img(1, size=(800, 400)), max_side=200, quality=90, min_side=32)
    assert out["size"] == [200, 100] and isinstance(out["phash"], int) and len(out["src_sha256"]) == 64
    assert Image.open(io.BytesIO(out["jpeg"])).size == (200, 100)
    small = images.process(_img(1, size=(40, 30)), max_side=200, quality=90, min_side=32)
    assert small["error"].startswith("too small") and "jpeg" not in small
    assert images.process(b"junk", 200, 90, 32)["error"].startswith("decode: ")


def test_decode_flattens_transparency_and_animation() -> None:
    rgba = Image.new("RGBA", (10, 10), (255, 0, 0, 0))                      # fully transparent red
    buf = io.BytesIO()
    rgba.save(buf, format="PNG")
    im = images.decode(buf.getvalue())
    assert im.mode == "RGB" and im.getpixel((5, 5)) == (255, 255, 255)     # white background
    frames = [Image.new("RGB", (8, 8), c) for c in ((0, 0, 255), (0, 255, 0))]
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:])
    assert images.decode(buf.getvalue()).size == (8, 8)
    assert images.decode(_img(2, mode="L")).mode == "RGB"
    assert images.resize_max_side(Image.new("RGB", (50, 20)), 100).size == (50, 20)


def test_read_bytes_from_folder_and_zip(tmp_path: Path) -> None:
    (tmp_path / "a.jpg").write_bytes(b"plain")
    with zipfile.ZipFile(tmp_path / "test-read.zip", "w") as z:
        z.writestr("x/1.jpg", b"zipped")
    assert images.read_bytes(tmp_path, "a.jpg", "test-read.zip") == b"plain"
    assert images.read_bytes(tmp_path, "zip:x/1.jpg", "test-read.zip") == b"zipped"
    assert images.read_bytes(tmp_path, "zip:x/1.jpg", "test-read.zip") == b"zipped"      # cached handle
    images._zip_cache.pop("test-read.zip").close()


def test_worker_writes_staged_jpeg(tmp_path: Path) -> None:
    (tmp_path / "ok.jpg").write_bytes(_img(3))
    staging = tmp_path / "staging"
    staging.mkdir()
    prepare._init_worker(str(tmp_path), str(staging), {"max_side": 64, "jpeg_quality": 80, "min_side": 16})
    r = prepare._work((7, "ok.jpg"))
    assert r["idx"] == 7 and "jpeg" not in r and (staging / "0000007.jpg").exists()
    assert prepare._work((8, "missing.jpg"))["error"].startswith("read: FileNotFoundError")


# --- GCS fakes -------------------------------------------------------------------------------------

class FakeBlob:
    def __init__(self, store: dict, name: str) -> None:
        self.store, self.name = store, name

    def exists(self) -> bool:
        return self.name in self.store

    def download_as_text(self) -> str:
        return self.store[self.name]


class FakeClient:
    def __init__(self, store: dict | None = None) -> None:
        self.store = store if store is not None else {}

    def bucket(self, name: str):
        return types.SimpleNamespace(name=name, blob=lambda n: FakeBlob(self.store, n))

    def list_blobs(self, bucket: str, prefix: str = ""):
        return [types.SimpleNamespace(name=n) for n in sorted(self.store) if n.startswith(prefix)]


@pytest.fixture()
def transfers(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Fake transfer_manager: downloads write the blob text into files, uploads are recorded."""
    from google.cloud.storage import transfer_manager

    rec: dict = {"uploads": [], "fail": False}

    def download(bucket, names, destination_directory, blob_name_prefix, max_workers, worker_type):
        rec["download_prefix"] = blob_name_prefix
        out = []
        for n in names:
            p = Path(destination_directory) / n
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")
            out.append(RuntimeError("boom") if rec["fail"] else None)
        return out

    def upload(bucket, files, source_directory, blob_name_prefix, max_workers, worker_type):
        rec["uploads"] += [f"gs://{bucket.name}/{blob_name_prefix}{f}" for f in files]
        return [RuntimeError("boom") if rec["fail"] else None for _ in files]

    monkeypatch.setattr(transfer_manager, "download_many_to_path", download)
    monkeypatch.setattr(transfer_manager, "upload_many_from_filenames", upload)
    return rec


def test_download_and_upload(tmp_path: Path, transfers: dict) -> None:
    assert cloud._split("gs://b/raw/v1/") == ("b", "raw/v1")
    client = FakeClient({"raw/v1/BD-Food33/a.jpg": "", "raw/v1/BD-Food33/": "", "raw/v2/other": ""})
    assert cloud.download_prefix(client, "gs://b/raw/v1", tmp_path / "raw") == 1
    assert (tmp_path / "raw" / "BD-Food33" / "a.jpg").exists() and transfers["download_prefix"] == "raw/v1/"
    with pytest.raises(FileNotFoundError):
        cloud.download_prefix(client, "gs://b/raw/v9", tmp_path / "raw")

    src = tmp_path / "out"
    (src / "shards").mkdir(parents=True)
    (src / "shards" / "train-00000.tar").write_bytes(b"t")
    (src / "manifest.json").write_text("{}")
    assert cloud.upload_dir(client, src, "gs://b/finetune/v1") == 2
    assert sorted(transfers["uploads"]) == ["gs://b/finetune/v1/manifest.json", "gs://b/finetune/v1/shards/train-00000.tar"]

    transfers["fail"] = True
    with pytest.raises(RuntimeError, match="1 downloads failed"):
        cloud.download_prefix(client, "gs://b/raw/v1", tmp_path / "raw")
    with pytest.raises(RuntimeError, match="2 uploads failed"):
        cloud.upload_dir(client, src, "gs://b/finetune/v1")


@pytest.fixture()
def cloud_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Work dir in tmp_path; the env vars cloud.main() sets are restored after the test."""
    import google.cloud.storage

    for k in ("DATASETS_DIR", "DATA_DIR", "FT_DATA_VERSION", "LIMIT_PER_CLASS"):
        monkeypatch.setenv(k, "unset")
    monkeypatch.setenv("WORK_DIR", str(tmp_path / "work"))
    store: dict = {"raw/v1/BD-Food33/Tea/tea_000.jpg": ""}
    monkeypatch.setattr(google.cloud.storage, "Client", lambda *a, **k: FakeClient(store))
    return store


def test_main_builds_and_uploads(tmp_path: Path, cloud_env: dict, transfers: dict,
                                 monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_prepare() -> None:
        import os

        calls.append({k: os.environ[k] for k in ("DATASETS_DIR", "DATA_DIR", "FT_DATA_VERSION", "LIMIT_PER_CLASS")})
        out = Path(os.environ["DATA_DIR"]) / "finetune" / os.environ["FT_DATA_VERSION"]
        (out / "shards").mkdir(parents=True, exist_ok=True)
        (out / "shards" / "train-00000.tar").write_bytes(b"t")
        (out / "manifest.json").write_text(json.dumps({"counts": {"train": {"bd33": 1}}}))

    monkeypatch.setattr(prepare, "main", fake_prepare)
    flag = tmp_path / "kfp" / "data_uri"
    cloud.main(["--raw-uri", "gs://b/raw/v1", "--out-uri", "gs://b/finetune/smoke/", "--limit-per-class", "20",
                "--data-uri-out", str(flag)])

    work = tmp_path / "work"
    assert calls == [{"DATASETS_DIR": str(work / "raw"), "DATA_DIR": str(work / "data"), "FT_DATA_VERSION": "smoke",
                      "LIMIT_PER_CLASS": "20"}]
    assert (work / "raw" / "BD-Food33" / "Tea" / "tea_000.jpg").exists()
    assert "gs://b/finetune/smoke/shards/train-00000.tar" in transfers["uploads"]
    assert flag.read_text() == "gs://b/finetune/smoke/"


def test_main_reuses_an_identical_build(tmp_path: Path, cloud_env: dict, transfers: dict,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    from dishmatch_core import versioning

    monkeypatch.setenv("FT_DATA_VERSION", "v1")
    monkeypatch.setenv("LIMIT_PER_CLASS", "0")
    cfg = prepare.load_config()
    cloud_env["finetune/v1/manifest.json"] = json.dumps({"config_hash": versioning.config_hash(cfg), "counts": {}})
    monkeypatch.setattr(prepare, "main", lambda: pytest.fail("must not rebuild"))
    cloud.main(["--raw-uri", "gs://b/raw/v1", "--out-uri", "gs://b/finetune/v1"])
    assert not transfers["uploads"]
