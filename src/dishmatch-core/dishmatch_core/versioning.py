"""Lightweight data/version tracking.

Every pipeline stage writes a ``manifest.json`` describing exactly what it produced
(config, upstream snapshot ids, per-file SHA-256). Downstream stages record the SHA-256 of
the upstream manifest they consumed, so any artifact can be traced back to the raw data
snapshot it came from without a heavyweight tool.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def config_hash(config: dict[str, Any]) -> str:
    """Stable hash of a config dict (used to decide whether a stage can be skipped)."""
    payload = json.dumps(config, sort_keys=True, default=str).encode()
    return sha256_bytes(payload)[:16]


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str))
    tmp.replace(path)


def read_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Manifest {path} not found. Run the upstream stage first (see README.md)."
        )
    return json.loads(path.read_text())


def manifest_is_current(path: Path, config: dict[str, Any]) -> bool:
    """True if a manifest exists and was produced with the same config hash."""
    if not path.exists():
        return False
    try:
        return read_manifest(path).get("config_hash") == config_hash(config)
    except (json.JSONDecodeError, OSError):
        return False


def content_fingerprint(manifest: dict[str, Any]) -> str:
    """Hash of what a stage *produced* (config hash + every output file hash).

    Downstream stages key on this instead of the manifest file's own bytes, so re-running an
    upstream stage that yields identical data (only ``created_at`` differs) does not force a
    cascade of re-processing.
    """
    payload = json.dumps({"config_hash": manifest.get("config_hash"), "files": manifest.get("files", {})}, sort_keys=True)
    return sha256_bytes(payload.encode())


def hash_files(paths: list[Path], root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)).replace("\\", "/"): sha256_file(p) for p in sorted(paths)}
