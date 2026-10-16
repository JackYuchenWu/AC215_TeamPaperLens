"""CLI for the data-processor service.

  python -m paperlens_processor preprocess [--version V]     raw pages -> papers/citations parquet + dataset manifest
  python -m paperlens_processor index [--only bm25|specter2]  BM25 index + SPECTER2 vectors (artifacts/)
  python -m paperlens_processor load-vectors                  SPECTER2 vectors -> ChromaDB collection
  python -m paperlens_processor all                           preprocess + index + load-vectors (the compose default)
  python -m paperlens_processor build-dense --model bge-large|qwen3-0.6b|all   comparison encoders (model-training)
  python -m paperlens_processor search "query" [--method bm25|specter2|hybrid|all] [-k 5]

Every step is idempotent: outputs that match their manifest (sha256) are reused, not rebuilt.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

from paperlens_data.config import PROFILES, DatasetConfig, config_for
from paperlens_data.config import Paths as DataPaths
from paperlens_data.ingest import iter_raw_works
from paperlens_data.versioning import file_record, git_commit, sha256_file, utc_now

from paperlens_retrieval import vector_store
from paperlens_retrieval.bm25 import build_bm25
from paperlens_retrieval.config import Paths
from paperlens_retrieval.corpus import Corpus
from paperlens_retrieval.dense import DENSE_MODELS, build_dense, index_dir
from paperlens_retrieval.retriever import PaperLensRetriever
from paperlens_retrieval.specter2 import build_specter2, upgrade_manifest

from .preprocess import preprocess

log = logging.getLogger("paperlens_processor")


def setup_logging(paths: Paths, name: str) -> None:
    paths.log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(paths.log_dir / f"data_processor_{name}_{stamp}.log", encoding="utf-8")],
    )
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock", "adapters", "bm25s", "chromadb"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ---- step 1: preprocess ----

def processed_is_current(cfg: DatasetConfig, paths: DataPaths) -> bool:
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


def run_preprocess(cfg: DatasetConfig, paths: DataPaths, force: bool = False) -> dict | None:
    if not force and processed_is_current(cfg, paths):
        log.info("processed %s matches its manifest (sha256 verified) -- skipping preprocess", cfg.version)
        return None
    raw_dir = paths.raw_dir(cfg.version)
    ingest_path = raw_dir / "ingest_manifest.json"
    if not ingest_path.exists():
        raise RuntimeError(f"no finished pull at {raw_dir}; run the data-collector first")
    ingest_manifest = json.loads(ingest_path.read_text())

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


# ---- step 2: indexes ----

def _up_to_date(index_dir, corpus: Corpus) -> bool:
    """An index is reused only if it was built from exactly this dataset file."""
    m = index_dir / "manifest.json"
    return (m.exists() and (index_dir / "doc_ids.json").exists()
            and json.loads(m.read_text()).get("dataset_papers_sha256") == corpus.papers_sha256)


def cmd_index(paths: Paths, only: str | None, device: str, force: bool) -> None:
    corpus = Corpus.load(paths, verify_hash=True)
    for name, index_dir_, build in (("bm25", paths.bm25_dir, lambda: build_bm25(corpus, paths.bm25_dir)),
                                    ("specter2", paths.specter2_dir,
                                     lambda: build_specter2(corpus, paths.specter2_dir, device=device))):
        if only not in (None, name):
            continue
        if not force and _up_to_date(index_dir_, corpus):
            log.info("%s index at %s is up to date with %s -- skipping (use --force to rebuild)",
                     name, index_dir_, corpus.dataset_version)
            if name == "specter2":
                upgrade_manifest(index_dir_)
            continue
        build()


# ---- step 3: vectors -> ChromaDB ----

def cmd_load_vectors(paths: Paths, force: bool) -> None:
    result = vector_store.load_into_chroma(paths.specter2_dir, force=force)
    log.info("ChromaDB: %s", {k: v for k, v in result.items() if k != "embeddings_sha256"})


def cmd_build_dense(paths: Paths, model: str, device: str, force: bool) -> None:
    corpus = Corpus.load(paths, verify_hash=True)
    for name in (DENSE_MODELS if model == "all" else [model]):
        if not force and _up_to_date(index_dir(paths, name), corpus):
            log.info("dense index %s is up to date -- skipping (use --force to rebuild)", name)
            continue
        build_dense(corpus, name, paths, device)


def cmd_search(paths: Paths, query: str, method: str, k: int, device: str) -> None:
    r = PaperLensRetriever(paths, device=device, load_specter2=method != "bm25")
    for m in (["bm25", "specter2", "hybrid"] if method == "all" else [method]):
        t = time.perf_counter()
        results = r.search(query, m, k)
        log.info("%s | query=%r | %d results in %.1f ms", m, query, len(results), 1000 * (time.perf_counter() - t))
        for x in results:
            print(f"  {x['rank']:>2}. [{x['score']:.3f}] {x['title']} ({x['year']}, {x['venue']})")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="paperlens_processor", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["preprocess", "index", "load-vectors", "all", "build-dense", "search"])
    p.add_argument("query", nargs="?", help="query text for `search`")
    p.add_argument("--version", default=os.environ.get("PAPERLENS_DATASET_VERSION", DatasetConfig.version),
                   help=f"dataset version id; named profiles: {', '.join(PROFILES)}")
    p.add_argument("--max-papers", type=int, default=None, help="must match the collector's pull (dev profiles)")
    p.add_argument("--only", choices=["bm25", "specter2"])
    p.add_argument("--model", choices=[*DENSE_MODELS, "all"], default="all", help="for build-dense")
    p.add_argument("--method", choices=["bm25", "specter2", "hybrid", "all"], default="all")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--force", action="store_true", help="redo a step even if its outputs are up to date")
    args = p.parse_args(argv)

    os.environ["PAPERLENS_DATASET_VERSION"] = args.version   # retrieval Paths read it
    paths = Paths(dataset_version=args.version)
    setup_logging(paths, args.command)

    if args.command in ("preprocess", "all"):
        run_preprocess(config_for(args.version, args.max_papers), DataPaths(), force=args.force)
    if args.command in ("index", "all"):
        cmd_index(paths, args.only, args.device, args.force)
    if args.command in ("load-vectors", "all"):
        if args.command == "all" and vector_store.backend() != "chroma":
            log.info("PAPERLENS_VECTOR_STORE=%s -- not loading ChromaDB", vector_store.backend())
        else:
            cmd_load_vectors(paths, args.force)
    if args.command == "build-dense":
        cmd_build_dense(paths, args.model, args.device, args.force)
    if args.command == "search":
        if not args.query:
            p.error("search needs a query")
        cmd_search(paths, args.query, args.method, args.k, args.device)


if __name__ == "__main__":
    main()
