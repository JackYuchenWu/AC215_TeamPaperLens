"""Lightweight dataset versioning.

Every processed dataset gets a manifest at data/metadata/<version>.json holding
the exact OpenAlex query, row counts at each preprocessing step, and SHA-256
hashes of the output files. The manifest is committed to git; the parquet files
are not. Downstream indexes record the dataset version + hash they were built
from, so any result can be traced back to its exact data.
"""

from __future__ import annotations

import hashlib
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def file_record(path: Path, rows: int | None = None) -> dict:
    rec = {"path": path.as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
    if rows is not None:
        rec["rows"] = rows
    return rec


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
