"""CLI for the model-training service: evaluates the retrieval models (we adapt pretrained models; nothing is
trained yet). Reads the corpus and indexes written by the data-processor; SPECTER2 is searched through the
vector store set by PAPERLENS_VECTOR_STORE (ChromaDB in docker compose).

  python -m paperlens_eval evaluate     baseline_v1: BM25 vs SPECTER2 quality + latency + sample queries
  python -m paperlens_eval latency      latency only, e.g. CPU numbers inside Docker
  python -m paperlens_eval bias         bias_v1: popularity/recency bias, hybrid, time-aware protocol
  python -m paperlens_eval benchmark    content_v1: survey + citation benchmarks, long-tail metrics, encoders
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

from paperlens_retrieval.config import Paths
from paperlens_retrieval.retriever import PaperLensRetriever
from paperlens_retrieval.versioning import git_commit, utc_now

from . import benchmark, bias
from .evaluate import (evaluate_quality, latency_label, measure_latency, sample_queries, sample_queries_markdown,
                       write_report)

log = logging.getLogger("paperlens_eval")
EXPERIMENT = "baseline_v1"


def setup_logging(paths: Paths, name: str) -> None:
    paths.log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(paths.log_dir / f"model_training_{name}_{stamp}.log", encoding="utf-8")],
    )
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock", "adapters", "bm25s", "chromadb"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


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


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="paperlens_eval", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["evaluate", "latency", "bias", "benchmark"])
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    args = p.parse_args(argv)

    paths = Paths()
    setup_logging(paths, args.command)
    if args.command == "evaluate":
        cmd_evaluate(paths, args.device)
    elif args.command == "latency":
        cmd_latency(paths, args.device)
    elif args.command == "bias":
        bias.run(PaperLensRetriever(paths, device=args.device), paths.experiments_dir / bias.EXPERIMENT)
    elif args.command == "benchmark":
        benchmark.run(PaperLensRetriever(paths, device=args.device), paths.experiments_dir / benchmark.EXPERIMENT)


if __name__ == "__main__":
    main()
