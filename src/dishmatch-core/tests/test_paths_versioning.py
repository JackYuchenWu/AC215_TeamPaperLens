"""Unit tests for the data-layout helpers (paths) and the manifest/version tracking (versioning).

Both modules are pure: paths only reads DATA_DIR / DATA_VERSION / MODEL_VERSION (set with
monkeypatch), and versioning reads and writes small files under ``tmp_path``.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from dishmatch_core import paths, versioning


def test_paths_defaults(monkeypatch):
    for var in ("DATA_DIR", "DATA_VERSION", "MODEL_VERSION"):
        monkeypatch.delenv(var, raising=False)
    assert paths.data_root() == Path("/data")
    assert paths.data_version() == "v1" and paths.model_version() == "v1"
    assert paths.raw_dir() == Path("/data/raw/v1")
    assert paths.processed_dir() == Path("/data/processed/v1")
    assert paths.models_dir() == Path("/data/models/v1")


def test_paths_from_env_and_explicit_version(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DATA_VERSION", "v7")
    monkeypatch.setenv("MODEL_VERSION", "m3")
    assert paths.raw_dir() == tmp_path / "raw" / "v7"
    assert paths.processed_dir() == tmp_path / "processed" / "v7"
    assert paths.models_dir() == tmp_path / "models" / "m3"
    assert paths.raw_dir("v2") == tmp_path / "raw" / "v2"
    assert paths.processed_dir("v2") == tmp_path / "processed" / "v2"
    assert paths.models_dir("m9") == tmp_path / "models" / "m9"


def test_utc_now_is_iso_seconds():
    stamp = versioning.utc_now()
    parsed = datetime.fromisoformat(stamp)
    assert parsed.utcoffset().total_seconds() == 0 and parsed.microsecond == 0


def test_sha256_file_matches_bytes_hash_across_chunks(tmp_path):
    p = tmp_path / "blob.bin"
    data = bytes(range(256)) * 50
    p.write_bytes(data)
    assert versioning.sha256_file(p, chunk_size=1000) == versioning.sha256_bytes(data)
    assert versioning.sha256_file(p) == versioning.sha256_bytes(data)


def test_config_hash_ignores_key_order_and_handles_non_json():
    a = versioning.config_hash({"x": 1, "y": [1, 2], "p": Path("a")})
    b = versioning.config_hash({"p": Path("a"), "y": [1, 2], "x": 1})
    assert a == b and len(a) == 16
    assert versioning.config_hash({"x": 2}) != versioning.config_hash({"x": 1})


def test_write_and_read_manifest_roundtrip(tmp_path):
    path = tmp_path / "nested" / "dir" / "manifest.json"
    versioning.write_manifest(path, {"b": 1, "a": Path("x"), "config_hash": "abc"})
    assert json.loads(path.read_text()) == {"a": "x", "b": 1, "config_hash": "abc"}
    assert not path.with_suffix(".json.tmp").exists()  # written atomically via a temp file
    assert versioning.read_manifest(path)["config_hash"] == "abc"


def test_read_manifest_missing_has_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Run the upstream stage first"):
        versioning.read_manifest(tmp_path / "nope.json")


def test_manifest_is_current(tmp_path):
    config = {"stage": "x", "seed": 1}
    path = tmp_path / "manifest.json"
    assert not versioning.manifest_is_current(path, config)  # missing
    versioning.write_manifest(path, {"config_hash": versioning.config_hash(config)})
    assert versioning.manifest_is_current(path, config)
    assert not versioning.manifest_is_current(path, {**config, "seed": 2})
    path.write_text("{not json")
    assert not versioning.manifest_is_current(path, config)  # corrupt -> treat as stale


def test_content_fingerprint_ignores_timestamps():
    base = {"config_hash": "c1", "files": {"a.jpg": "h1"}, "created_at": "2024-01-01T00:00:00+00:00"}
    later = {**base, "created_at": "2025-06-01T12:00:00+00:00"}
    assert versioning.content_fingerprint(base) == versioning.content_fingerprint(later)
    assert versioning.content_fingerprint(base) != versioning.content_fingerprint({**base, "files": {"a.jpg": "h2"}})
    assert versioning.content_fingerprint({}) == versioning.content_fingerprint({"files": {}, "config_hash": None})


def test_hash_files_uses_posix_relative_paths(tmp_path):
    (tmp_path / "sub").mkdir()
    b, a = tmp_path / "sub" / "b.txt", tmp_path / "a.txt"
    b.write_text("bee")
    a.write_text("ay")
    hashes = versioning.hash_files([b, a], tmp_path)
    assert list(hashes) == ["a.txt", "sub/b.txt"]
    assert hashes["sub/b.txt"] == versioning.sha256_bytes(b"bee")
