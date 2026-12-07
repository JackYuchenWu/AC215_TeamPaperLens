"""WebDataset-style tar shards: ``<key>.jpg`` + ``<key>.json`` per sample, ``<split>-<nnnnn>.tar``.

The trainer (src/model-finetune) reads the same layout with its own copy of ``read_shard``.
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Iterator


def _add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = 0                     # deterministic shards: same input -> same bytes -> same sha256
    info.mode = 0o644
    tar.addfile(info, io.BytesIO(data))


def write_shards(samples: list[tuple[str, bytes, dict]], out_dir: Path, split: str, shard_size: int) -> list[Path]:
    """samples: (key, jpeg_bytes, metadata). Returns the shard paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for s in range(0, len(samples), shard_size):
        p = out_dir / f"{split}-{s // shard_size:05d}.tar"
        with tarfile.open(p, "w", format=tarfile.PAX_FORMAT) as tar:
            for key, jpeg, meta in samples[s:s + shard_size]:
                _add(tar, f"{key}.jpg", jpeg)
                _add(tar, f"{key}.json", json.dumps(meta, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        paths.append(p)
    return paths


def read_shard(path: Path) -> Iterator[tuple[str, bytes, dict]]:
    pending: dict[str, dict] = {}
    with tarfile.open(path, "r") as tar:
        for m in tar:
            if not m.isfile():
                continue
            key, ext = m.name.rsplit(".", 1)
            slot = pending.setdefault(key, {})
            slot[ext] = tar.extractfile(m).read()
            if "jpg" in slot and "json" in slot:
                yield key, slot["jpg"], json.loads(slot["json"].decode("utf-8"))
                del pending[key]
