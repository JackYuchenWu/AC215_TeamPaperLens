"""CLI: python -m paperlens_data {ingest,preprocess,all} [options]"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from .config import PROFILES, DatasetConfig, Paths, config_for
from .ingest import ingest, iter_raw_works
from .preprocess import preprocess
from .versioning import file_record, git_commit, sha256_file, utc_now

log = logging.getLogger("paperlens_data")


def setup_logging(paths: Paths, name: str) -> None:
    paths.log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(paths.log_dir / f"{name}_{stamp}.log", encoding="utf-8"),
    ]
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(name)s | %(message)s")


def processed_is_current(cfg: DatasetConfig, paths: Paths) -> bool:
    """True if the processed files on disk are exactly the ones recorded in the manifest."""
    mpath = paths.manifest_path(cfg.version)
    if not mpath.exists():
        return False
    manifest = json.loads(mpath.read_text())
    if manifest.get("config") != cfg.to_dict():
        return False
    out = paths.processed_dir(cfg.version)
    for name in ("papers", "citations"):
        f = out / f"{name}.parquet"
        if not f.exists() or sha256_file(f) != manifest["files"][name]["sha256"]:
            return False
    return True


def run_preprocess(cfg: DatasetConfig, paths: Paths, force: bool = False) -> dict | None:
    if not force and processed_is_current(cfg, paths):
        log.info("processed %s matches its manifest (sha256 verified) -- skipping preprocess", cfg.version)
        return None
    raw_dir = paths.raw_dir(cfg.version)
    ingest_manifest = json.loads((raw_dir / "ingest_manifest.json").read_text())

    t0 = time.perf_counter()
    papers, citations, summary = preprocess(iter_raw_works(raw_dir), cfg)

    out = paths.processed_dir(cfg.version)
    out.mkdir(parents=True, exist_ok=True)
    papers_path, citations_path = out / "papers.parquet", out / "citations.parquet"
    papers.to_parquet(papers_path, index=False)
    citations.to_parquet(citations_path, index=False)

    manifest = {
        "dataset_name": "openalex_nlp",
        "dataset_version": cfg.version,
        "created_at": utc_now(),
        "source": "OpenAlex REST API (https://api.openalex.org/works)",
        "config": cfg.to_dict(),
        "ingest": {k: v for k, v in ingest_manifest.items() if k != "config"},
        "preprocess_seconds": round(time.perf_counter() - t0, 1),
        "stats": summary,
        "files": {
            "papers": file_record(papers_path, len(papers)),
            "citations": file_record(citations_path, len(citations)),
        },
        "schema": {
            "papers": {c: str(t) for c, t in papers.dtypes.items()},
            "citations": {c: str(t) for c, t in citations.dtypes.items()},
        },
        "code_git_commit": git_commit(),
    }
    mpath = paths.manifest_path(cfg.version)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=2))
    log.info("wrote %s (%d papers) and %s (%d edges)", papers_path, len(papers), citations_path, len(citations))
    log.info("dataset manifest: %s", mpath)
    return manifest


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="paperlens_data", description=__doc__)
    p.add_argument("command", choices=["ingest", "preprocess", "all"])
    p.add_argument("--version", default=DatasetConfig.version,
                   help=f"dataset version id; named profiles: {', '.join(PROFILES)}")
    p.add_argument("--max-papers", type=int, default=None,
                   help="override the profile's size (v1: 20000; v2: every matching work)")
    p.add_argument("--force", action="store_true",
                   help="re-download / re-process even if complete, verified outputs exist")
    args = p.parse_args(argv)

    cfg = config_for(args.version, args.max_papers)
    paths = Paths()
    setup_logging(paths, f"data_pipeline_{args.command}")
    log.info("dataset %s | filter=%s | max_papers=%s | local language=%s (+missing: %s) | links=%s",
             cfg.version, cfg.api_filter, cfg.max_papers or "all", cfg.local_language, cfg.keep_missing_language,
             bool(cfg.capture_links))

    if args.command in ("ingest", "all"):
        ingest(cfg, paths, force=args.force)
    if args.command in ("preprocess", "all"):
        run_preprocess(cfg, paths, force=args.force)


if __name__ == "__main__":
    main()
