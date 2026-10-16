"""CLI for the retrieval core.

  python -m paperlens_retrieval build [--only bm25|specter2] [--device auto|cpu|cuda]
  python -m paperlens_retrieval evaluate [--device ...]     # quality + latency + sample queries
  python -m paperlens_retrieval latency --device cpu        # latency only, e.g. CPU numbers for Docker
  python -m paperlens_retrieval search "query text" [--method bm25|specter2|hybrid|all] [-k 5]
  python -m paperlens_retrieval bias                         # bias_v1: popularity/recency bias, hybrid, time-aware
  python -m paperlens_retrieval build-dense --model bge-large|qwen3-0.6b|all   # extra dense indexes
  python -m paperlens_retrieval benchmark                    # content_v1: survey + citation benchmarks, long tail
  python -m paperlens_retrieval all                          # build + evaluate
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

from . import benchmark, bias
from .bm25 import build_bm25
from .dense import DENSE_MODELS, build_dense, index_dir
from .config import Paths
from .corpus import Corpus
from .evaluate import (evaluate_quality, latency_label, measure_latency, sample_queries, sample_queries_markdown,
                       write_report)
from .retriever import PaperLensRetriever
from .specter2 import build_specter2
from .versioning import git_commit, utc_now

log = logging.getLogger("paperlens_retrieval")
EXPERIMENT = "baseline_v1"


def setup_logging(paths: Paths, name: str) -> None:
    paths.log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(paths.log_dir / f"retrieval_{name}_{stamp}.log", encoding="utf-8")],
    )
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock", "adapters", "bm25s"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _up_to_date(index_dir, corpus: Corpus) -> bool:
    """An index is reused only if it was built from exactly this dataset file."""
    m = index_dir / "manifest.json"
    return (m.exists() and (index_dir / "doc_ids.json").exists()
            and json.loads(m.read_text()).get("dataset_papers_sha256") == corpus.papers_sha256)


def cmd_build(paths: Paths, only: str | None, device: str, force: bool) -> None:
    corpus = Corpus.load(paths, verify_hash=True)
    for name, index_dir, build in (("bm25", paths.bm25_dir, lambda: build_bm25(corpus, paths.bm25_dir)),
                                   ("specter2", paths.specter2_dir,
                                    lambda: build_specter2(corpus, paths.specter2_dir, device=device))):
        if only not in (None, name):
            continue
        if not force and _up_to_date(index_dir, corpus):
            log.info("%s index at %s is up to date with %s -- skipping (use --force to rebuild)",
                     name, index_dir, corpus.dataset_version)
            continue
        build()


def cmd_build_dense(paths: Paths, model: str, device: str, force: bool) -> None:
    corpus = Corpus.load(paths, verify_hash=True)
    for name in (DENSE_MODELS if model == "all" else [model]):
        if not force and _up_to_date(index_dir(paths, name), corpus):
            log.info("dense index %s is up to date -- skipping (use --force to rebuild)", name)
            continue
        build_dense(corpus, name, paths, device)


def cmd_evaluate(paths: Paths, device: str) -> None:
    out_dir = paths.experiments_dir / EXPERIMENT
    out_dir.mkdir(parents=True, exist_ok=True)
    r = PaperLensRetriever(paths, device=device)

    samples = sample_queries(r)
    (out_dir / "sample_queries.json").write_text(json.dumps(samples, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "sample_queries.md").write_text(sample_queries_markdown(samples), encoding="utf-8")

    results = {"experiment": EXPERIMENT, "run_at": utc_now(), "code_git_commit": git_commit(),
               "versions": r.versions(), "quality": evaluate_quality(r, out_dir),
               "latency": measure_latency(r)}
    (out_dir / f"latency_{latency_label(results['latency'])}.json").write_text(json.dumps(results["latency"], indent=2))
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(out_dir, results)
    for m, s in results["quality"]["summary"].items():
        log.info("%-8s %s", m, "  ".join(f"{k}={v['mean']:.3f}" for k, v in s.items()))
    log.info("complementarity: %s", results["quality"]["complementarity"])
    log.info("wrote %s", out_dir / "report.md")


def cmd_latency(paths: Paths, device: str) -> None:
    out_dir = paths.experiments_dir / EXPERIMENT
    out_dir.mkdir(parents=True, exist_ok=True)
    lat = measure_latency(PaperLensRetriever(paths, device=device))
    (out_dir / f"latency_{latency_label(lat)}.json").write_text(json.dumps(lat, indent=2))


def cmd_search(paths: Paths, query: str, method: str, k: int, device: str) -> None:
    r = PaperLensRetriever(paths, device=device, load_specter2=method != "bm25")
    for m in (["bm25", "specter2", "hybrid"] if method == "all" else [method]):
        t = time.perf_counter()
        results = r.search(query, m, k)
        log.info("%s | query=%r | %d results in %.1f ms", m, query, len(results), 1000 * (time.perf_counter() - t))
        for x in results:
            print(f"  {x['rank']:>2}. [{x['score']:.3f}] {x['title']} ({x['year']}, {x['venue']})")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="paperlens_retrieval", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["build", "build-dense", "evaluate", "latency", "search", "bias", "benchmark",
                                       "all"])
    p.add_argument("--model", choices=[*DENSE_MODELS, "all"], default="all", help="for build-dense")
    p.add_argument("query", nargs="?", help="query text for `search`")
    p.add_argument("--only", choices=["bm25", "specter2"])
    p.add_argument("--method", choices=["bm25", "specter2", "hybrid", "all"], default="all")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--force", action="store_true", help="rebuild indexes even if up to date")
    args = p.parse_args(argv)

    paths = Paths()
    setup_logging(paths, args.command)
    if args.command in ("build", "all"):
        cmd_build(paths, args.only, args.device, args.force)
    if args.command in ("evaluate", "all"):
        cmd_evaluate(paths, args.device)
    if args.command == "build-dense":
        cmd_build_dense(paths, args.model, args.device, args.force)
    if args.command == "benchmark":
        benchmark.run(PaperLensRetriever(paths, device=args.device), paths.experiments_dir / benchmark.EXPERIMENT)
    if args.command == "bias":
        bias.run(PaperLensRetriever(paths, device=args.device), paths.experiments_dir / bias.EXPERIMENT)
    if args.command == "latency":
        cmd_latency(paths, args.device)
    if args.command == "search":
        if not args.query:
            p.error("search needs a query")
        cmd_search(paths, args.query, args.method, args.k, args.device)


if __name__ == "__main__":
    main()
