"""CLI: python -m paperlens_data ingest [--version V] [--max-papers N] [--force]

Pulls raw OpenAlex work records into data/raw/<version>/ (one gzip'd page per request, resumable).
Cleaning and indexing happen in the data-processor service.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from .config import PROFILES, DatasetConfig, Paths, config_for
from .ingest import ingest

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


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="paperlens_data", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["ingest"])
    p.add_argument("--version", default=DatasetConfig.version,
                   help=f"dataset version id; named profiles: {', '.join(PROFILES)}")
    p.add_argument("--max-papers", type=int, default=None,
                   help="override the profile's size (v1: 20000; v2: every matching work)")
    p.add_argument("--force", action="store_true", help="re-download even if a complete pull exists")
    args = p.parse_args(argv)

    cfg = config_for(args.version, args.max_papers)
    paths = Paths()
    setup_logging(paths, f"data_collector_{args.command}")
    log.info("dataset %s | filter=%s | max_papers=%s", cfg.version, cfg.api_filter, cfg.max_papers or "all")
    ingest(cfg, paths, force=args.force)


if __name__ == "__main__":
    main()
