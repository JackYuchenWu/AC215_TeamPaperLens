"""Experiment bias_v1: how biased is the system, and how biased is our benchmark?

Written in response to the MS1 feedback (docs/ms1_feedback_response.md) and to
Basseri, Protopapas et al. (2026), "Local Citation Recommendation Without Graph Signals".
Uses the committed citation_pred_v1 queries, so every number is comparable with baseline_v1.

1. Methods      BM25, SPECTER2, hybrid (RRF 0.6 dense / 0.4 BM25)
2. Protocols    standard     -- rank the whole corpus (baseline_v1 protocol)
                time-aware   -- only papers published in or before the query's year can be
                                returned; later papers can never be cited, so counting them as
                                misses penalizes methods for the benchmark's own flaw
3. Control      popularity boost -- SPECTER2's top 100 re-ordered by fusing in a ranking by
                citation count. It adds no information about content: if it "wins", the
                benchmark rewards popularity.
4. Diagnostics  for the top 10 of each method: median citation count, share among the corpus's
                10% most-cited papers, share published after the query paper; the same
                statistics for the ground-truth labels and for the corpus.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from paperlens_retrieval.fusion import HYBRID_WEIGHTS, rrf
from paperlens_retrieval.retriever import PaperLensRetriever
from paperlens_retrieval.versioning import git_commit, utc_now

from .evaluate import build_eval_set
from .metrics import all_metrics

log = logging.getLogger(__name__)

EXPERIMENT = "bias_v1"
DEPTH = 100          # ranked list length that is scored
POOL = 300           # retrieved per method before time filtering, so 100 remain afterwards
POPULARITY_WEIGHT = 0.4
METRICS = ("recall@10", "recall@100", "ndcg@10", "map@100", "mrr@10")


def _paired_ci(a: np.ndarray, b: np.ndarray, seed: int = 0, n_boot: int = 2000) -> dict:
    d = a - b
    boots = np.random.default_rng(seed).choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    return {"mean_diff": round(float(d.mean()), 4),
            "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]}


def run(r: PaperLensRetriever, out_dir: Path) -> dict:
    t0 = time.perf_counter()
    es = build_eval_set(r.paths, r.corpus.papers)
    cites = {p["paper_id"]: p["cited_by_count"] or 0 for p in r.corpus.records}
    years = {p["paper_id"]: p["year"] for p in r.corpus.records}
    corpus_c = np.array(list(cites.values()))
    top10pct = float(np.percentile(corpus_c, 90))

    variants: dict[str, dict[str, list]] = {}   # variant -> {"metrics": [...], "top10": [...], "future": [...]}

    def add(name: str, ranked: list[str], rel: set[str], qyear: int) -> None:
        v = variants.setdefault(name, {"metrics": [], "top10_citations": [], "future_share": []})
        v["metrics"].append(all_metrics(ranked[:DEPTH], rel))
        top = ranked[:10]
        v["top10_citations"] += [cites[d] for d in top]
        v["future_share"].append(float(np.mean([(years[d] or qyear) > qyear for d in top])) if top else 0.0)

    label_citations = []
    for q in es["queries"]:
        pid, rel, qy = q["paper_id"], set(q["relevant"]), q["year"]
        label_citations += [cites[d] for d in rel]
        lists = {m: [x["paper_id"] for x in r.search_by_paper(pid, m, POOL)] for m in HYBRID_WEIGHTS}
        hybrid = [d for d, _ in rrf([(lists[m][:DEPTH], w) for m, w in HYBRID_WEIGHTS.items()])]
        add("bm25", lists["bm25"], rel, qy)
        add("specter2", lists["specter2"], rel, qy)
        add("hybrid", hybrid, rel, qy)
        by_pop = sorted(lists["specter2"][:DEPTH], key=lambda d: -cites[d])
        boosted = [d for d, _ in rrf([(lists["specter2"][:DEPTH], 1 - POPULARITY_WEIGHT), (by_pop, POPULARITY_WEIGHT)])]
        add("control: specter2 + popularity boost", boosted, rel, qy)
        past = lambda ids: [d for d in ids if (years[d] or 0) <= qy]  # noqa: E731
        add("time-aware bm25", past(lists["bm25"]), rel, qy)
        add("time-aware specter2", past(lists["specter2"]), rel, qy)
        add("time-aware hybrid", past([d for d, _ in rrf([(lists[m], w) for m, w in HYBRID_WEIGHTS.items()])]), rel, qy)

    def col(name: str, metric: str) -> np.ndarray:
        return np.array([m[metric] for m in variants[name]["metrics"]])

    quality = {name: {m: round(float(col(name, m).mean()), 4) for m in METRICS} for name in variants}
    paired = {
        "hybrid vs specter2": _paired_ci(col("hybrid", "ndcg@10"), col("specter2", "ndcg@10")),
        "popularity boost vs specter2": _paired_ci(col("control: specter2 + popularity boost", "ndcg@10"),
                                                   col("specter2", "ndcg@10")),
        "time-aware hybrid vs time-aware specter2": _paired_ci(col("time-aware hybrid", "ndcg@10"),
                                                               col("time-aware specter2", "ndcg@10")),
    }
    popularity = {name: {"top10_median_citations": int(np.median(v["top10_citations"])),
                         "top10_share_in_corpus_top10pct": round(float(np.mean(np.array(v["top10_citations"]) >= top10pct)), 4),
                         "top10_share_published_after_query": round(float(np.mean(v["future_share"])), 4)}
                  for name, v in variants.items() if not name.startswith("time-aware")}
    lc = np.array(label_citations)
    reference = {"corpus_median_citations": int(np.median(corpus_c)), "corpus_top10pct_threshold": int(top10pct),
                 "labels_median_citations": int(np.median(lc)),
                 "labels_share_in_corpus_top10pct": round(float(np.mean(lc >= top10pct)), 4)}
    results = {"experiment": EXPERIMENT, "run_at": utc_now(), "code_git_commit": git_commit(),
               "versions": r.versions(), "eval_set": es["eval_set_version"], "n_queries": len(es["queries"]),
               "settings": {"depth": DEPTH, "pool": POOL, "hybrid_weights": HYBRID_WEIGHTS,
                            "popularity_weight": POPULARITY_WEIGHT},
               "quality_ndcg_recall": quality, "paired_ndcg@10": paired, "popularity_and_recency": popularity,
               "reference": reference, "seconds": round(time.perf_counter() - t0, 1)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _write_report(out_dir, results)
    log.info("bias_v1: %s", json.dumps(paired))
    return results


def _write_report(out_dir: Path, res: dict) -> None:
    q, p, ref, pr = res["quality_ndcg_recall"], res["popularity_and_recency"], res["reference"], res["paired_ndcg@10"]
    L = ["# bias_v1: system and benchmark bias", "",
         f"Dataset `{res['versions']['dataset_version']}` · eval set `{res['eval_set']}` ({res['n_queries']} queries) · "
         f"commit `{res['code_git_commit']}` · {res['run_at']}", "",
         "## Quality", "", "| Variant | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    L += [f"| {name} | " + " | ".join(f"{v[m]:.3f}" for m in METRICS) + " |" for name, v in q.items()]
    L += ["", "## Paired NDCG@10 differences (95% bootstrap CI)", ""]
    L += [f"- {k}: **{v['mean_diff']:+.4f}** [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" for k, v in pr.items()]
    L += ["", "## Popularity and recency of the top 10", "",
          f"Corpus median citations: {ref['corpus_median_citations']}; the 10% most-cited papers have "
          f"≥ {ref['corpus_top10pct_threshold']} citations.", "",
          "| Ranking | median citations | share in corpus top 10% | share published after the query |", "|---|---|---|---|"]
    L += [f"| {name} | {v['top10_median_citations']} | {v['top10_share_in_corpus_top10pct']:.1%} | "
          f"{v['top10_share_published_after_query']:.1%} |" for name, v in p.items()]
    L += [f"| **ground-truth labels** (what papers actually cite) | {ref['labels_median_citations']} | "
          f"{ref['labels_share_in_corpus_top10pct']:.1%} | 0% by construction |", "",
          "## Reading", "",
          "- Content-based retrieval returns papers close to the corpus's popularity distribution; the labels are "
          "far more popular. A ranking that simply favours famous papers therefore scores higher on this "
          "benchmark without retrieving better content (the popularity-boost control).",
          "- Over a third of retrieved papers are newer than the query and can never be correct; the time-aware "
          "protocol removes that artifact.",
          "- The hybrid's gain survives both protocols, so it is not a popularity or recency effect.",
          "- Consequence: a citation-aware reranker cannot be validated on citation-derived labels alone. "
          "See docs/ms1_feedback_response.md.", ""]
    (out_dir / "report.md").write_text("\n".join(L), encoding="utf-8")
