"""Step 1a: pull raw work records from the OpenAlex API.

Cursor paging, one gzip'd JSON file per page:
    data/raw/<version>/pages/00001.json.gz   {"cursor", "next_cursor", "results": [...]}
Each page stores the cursor needed for the next page, so an interrupted pull
resumes where it stopped. A finished pull is never re-downloaded unless --force.

Cost: one list request (up to 100 works) costs $0.0001 of OpenAlex budget.
Keyless budget is $0.10/day; a free API key (OPENALEX_API_KEY) gives 10x.
Since October 2026 cursor paging past the first page needs that key (HTTP 401 without it),
so any pull larger than 100 works requires OPENALEX_API_KEY.
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from .config import OPENALEX_API, DatasetConfig, Paths

log = logging.getLogger(__name__)

MAX_RETRIES = 6


def _params(cfg: DatasetConfig, cursor: str) -> dict:
    params = {
        "filter": cfg.api_filter,
        "sort": cfg.sort,
        "select": cfg.select,
        "per-page": cfg.per_page,
        "cursor": cursor,
    }
    if key := os.environ.get("OPENALEX_API_KEY"):
        params["api_key"] = key
    if mailto := os.environ.get("OPENALEX_MAILTO"):
        params["mailto"] = mailto
    return params


def _get(session: requests.Session, params: dict) -> requests.Response:
    """GET /works with exponential backoff on 429 / 5xx / network errors."""
    for attempt in range(MAX_RETRIES):
        try:
            resp = session.get(f"{OPENALEX_API}/works", params=params, timeout=60)
        except requests.RequestException as exc:
            wait = 2**attempt
            log.warning("network error (%s); retry in %ss", exc, wait)
            time.sleep(wait)
            continue
        if resp.status_code == 200:
            return resp
        if resp.status_code == 401:
            # Since mid-October 2026 OpenAlex requires a (free) API key to page past the first page
            # with a cursor. Without one only the first 100 works can be pulled.
            raise RuntimeError(
                "OpenAlex refused the request (401): an API key is required for cursor paging. "
                "Create a free key at https://openalex.org/settings/api and set OPENALEX_API_KEY "
                "(for Docker: a line OPENALEX_API_KEY=... in the repo's .env file). Re-running resumes "
                f"from the last saved page. Server message: {resp.text[:200]}"
            )
        if resp.status_code == 429 and resp.headers.get("X-RateLimit-Remaining-USD") == "0":
            raise RuntimeError(
                "OpenAlex daily budget exhausted. Set OPENALEX_API_KEY (free key = 10x budget) "
                f"or wait {resp.headers.get('X-RateLimit-Reset', '?')}s for the reset; "
                "re-running resumes from the last saved page."
            )
        if resp.status_code in (429, 500, 502, 503, 504):
            wait = float(resp.headers.get("Retry-After", 2**attempt))
            log.warning("HTTP %s; retry in %.0fs", resp.status_code, wait)
            time.sleep(wait)
            continue
        resp.raise_for_status()
    raise RuntimeError(f"OpenAlex request failed after {MAX_RETRIES} attempts")


def _page_path(pages_dir: Path, n: int) -> Path:
    return pages_dir / f"{n:05d}.json.gz"


def _existing_pages(pages_dir: Path) -> list[Path]:
    return sorted(pages_dir.glob("*.json.gz"))


def iter_raw_works(raw_dir: Path):
    """Yield raw OpenAlex work dicts from all saved pages, in pull order."""
    for page in _existing_pages(raw_dir / "pages"):
        with gzip.open(page, "rt", encoding="utf-8") as f:
            yield from json.load(f)["results"]


def ingest(cfg: DatasetConfig, paths: Paths, force: bool = False) -> dict:
    raw_dir = paths.raw_dir(cfg.version)
    pages_dir = raw_dir / "pages"
    manifest_path = raw_dir / "ingest_manifest.json"

    if force and raw_dir.exists():
        shutil.rmtree(raw_dir)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("status") == "complete" and manifest.get("config") == cfg.to_dict():
            log.info("raw pull for %s already complete (%d works) -- skipping download",
                     cfg.version, manifest["n_works"])
            return manifest
        if manifest.get("config") != cfg.to_dict():
            raise RuntimeError(
                f"{raw_dir} was pulled with a different config. Bump the dataset version or use --force."
            )
    pages_dir.mkdir(parents=True, exist_ok=True)

    # None = every matching work; the page count is then known from the first response
    target_pages = math.ceil(cfg.max_papers / cfg.per_page) if cfg.max_papers else None
    pages = _existing_pages(pages_dir)
    n_works, cursor = 0, "*"
    for p in pages:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            page = json.load(f)
        n_works += len(page["results"])
        cursor = page["next_cursor"]
    if pages:
        log.info("resuming: %d pages / %d works already on disk", len(pages), n_works)

    session = requests.Session()
    started = time.perf_counter()
    cost_usd, total_available = 0.0, None
    page_no = len(pages)

    first_response = True
    while (target_pages is None or page_no < target_pages) and cursor:
        params = _params(cfg, cursor)
        resp = _get(session, params)
        body = resp.json()
        meta = body["meta"]
        total_available = meta.get("count", total_available)
        cost_usd += float(meta.get("cost_usd") or resp.headers.get("X-RateLimit-Cost-USD") or 0)

        if first_response:
            first_response = False
            want = min(cfg.max_papers or total_available, total_available)
            if target_pages is None:
                target_pages = math.ceil(want / cfg.per_page)
            needed = target_pages - page_no
            remaining = resp.headers.get("X-RateLimit-Remaining-USD")
            log.info("filter matches %d works; pulling %d -> ~%d more requests (~$%.4f). Budget left today: $%s",
                     total_available, want, needed, needed * float(meta.get("cost_usd") or 0.0001), remaining)

        results = body["results"][: cfg.max_papers - n_works] if cfg.max_papers else body["results"]
        page_no += 1
        with gzip.open(_page_path(pages_dir, page_no), "wt", encoding="utf-8") as f:
            json.dump({"cursor": cursor, "next_cursor": meta.get("next_cursor"), "results": results}, f)
        n_works += len(results)
        cursor = meta.get("next_cursor")
        if page_no % 20 == 0 or not cursor or page_no == target_pages:
            log.info("page %d/%d: %d works so far (%.1fs, $%.4f spent)",
                     page_no, target_pages, n_works, time.perf_counter() - started, cost_usd)
        if not body["results"]:
            break

    raw_bytes = sum(p.stat().st_size for p in _existing_pages(pages_dir))
    manifest = {
        "dataset_version": cfg.version,
        "status": "complete",
        "config": cfg.to_dict(),
        "pulled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_works": n_works,
        "n_pages": page_no,
        "total_matching_in_openalex": total_available,
        "download_seconds_this_run": round(time.perf_counter() - started, 1),
        "api_cost_usd_this_run": round(cost_usd, 5),
        "raw_bytes_gzip": raw_bytes,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    log.info("ingest done: %d works, %.1f MB gzip on disk", n_works, raw_bytes / 1e6)
    return manifest
