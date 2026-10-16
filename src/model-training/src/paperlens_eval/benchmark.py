"""Experiment content_v1: the PaperLens evaluation after the MS1 feedback (direction A, content-first).

Benchmarks (committed query files, see evaluate.py):
  survey_v1         primary   -- survey title + abstract -> the papers the survey cites (expert-curated)
  citation_pred_v1  secondary -- paper title + abstract -> the papers it cites
Protocol: time-aware. Only papers published in or before the query's year can be returned, since later
papers can never be cited.

Metrics, per query, then averaged:
  standard   Recall@10/100, NDCG@10, MAP@100, MRR@10 against all relevant papers
  long tail  Recall@100 and NDCG@10 against the relevant papers OUTSIDE the corpus's 10% most-cited.
             This is PaperLens's purpose -- relevant papers that fame and keywords would not surface --
             and the metric a popularity boost cannot game (bias_v1 showed it games the standard ones).
  exposure   share of the top 10 among the 10% most-cited papers; their median citation count
Control: SPECTER2's ranking fused (RRF) with a pure citation-count ranking. A method is only better if it
beats SPECTER2 on long-tail NDCG@10 (paired 95% CI above 0) without a higher top-10 head share.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from paperlens_retrieval.dense import DENSE_MODELS, DenseIndex, index_dir
from paperlens_retrieval.fusion import HYBRID_WEIGHTS, rrf
from paperlens_retrieval.retriever import PaperLensRetriever
from paperlens_retrieval.versioning import git_commit, utc_now

from .evaluate import build_eval_set, build_survey_set
from .metrics import all_metrics, ndcg_at_k, recall_at_k

log = logging.getLogger(__name__)

EXPERIMENT = "content_v1"
DEPTH, POOL = 100, 300
HEAD_PERCENTILE = 90
REFERENCE = "specter2"
REPORT_METRICS = ("ndcg@10", "tail_ndcg@10", "recall@100", "tail_recall@100", "map@100", "head_share@10")


def _paired(a: np.ndarray, b: np.ndarray, seed: int = 0) -> dict:
    d = a - b
    boots = np.random.default_rng(seed).choice(d, size=(2000, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def run(r: PaperLensRetriever, out_dir: Path) -> dict:
    t0 = time.perf_counter()
    cites = {p["paper_id"]: p["cited_by_count"] or 0 for p in r.corpus.records}
    years = {p["paper_id"]: p["year"] for p in r.corpus.records}
    threshold = float(np.percentile(list(cites.values()), HEAD_PERCENTILE))
    head = {d for d, c in cites.items() if c >= threshold}

    dense = {n: DenseIndex(r.corpus, n, r.paths) for n in DENSE_MODELS if (index_dir(r.paths, n) / "manifest.json").exists()}
    log.info("methods: bm25, specter2, %s (+ hybrids, popularity control)", ", ".join(dense) or "no extra dense models")

    def rankings(pid: str) -> dict[str, list[str]]:
        base = {"bm25": [x["paper_id"] for x in r.search_by_paper(pid, "bm25", POOL)],
                "specter2": [x["paper_id"] for x in r.search_by_paper(pid, "specter2", POOL)]}
        base |= {n: [p for p, _ in idx.search_by_paper(pid, POOL)] for n, idx in dense.items()}
        fused = {f"hybrid({n}+bm25)": [d for d, _ in rrf([(base[n], HYBRID_WEIGHTS["specter2"]),
                                                            (base["bm25"], HYBRID_WEIGHTS["bm25"])])]
                 for n in base if n != "bm25"}
        pop = sorted(base[REFERENCE], key=lambda d: -cites[d])
        control = {"control: popularity boost": [d for d, _ in rrf([(base[REFERENCE], 0.6), (pop, 0.4)])]}
        return base | fused | control

    benches = {"survey_v1": build_survey_set(r.paths, r.corpus.papers),
               "citation_pred_v1": build_eval_set(r.paths, r.corpus.papers)}
    results: dict = {}
    per_query_rows = []
    for bname, es in benches.items():
        rows: dict[str, list[dict]] = {}
        label_cites = []
        for q in es["queries"]:
            pid, qy, rel = q["paper_id"], q["year"], set(q["relevant"])
            tail = rel - head
            label_cites += [cites[d] for d in rel]
            for m, ranked in rankings(pid).items():
                ranked = [d for d in ranked if (years[d] or 0) <= qy][:DEPTH]   # time-aware
                row = all_metrics(ranked, rel) | {
                    "tail_ndcg@10": ndcg_at_k(ranked, tail, 10) if tail else np.nan,
                    "tail_recall@100": recall_at_k(ranked, tail, 100) if tail else np.nan,
                    "head_share@10": float(np.mean([d in head for d in ranked[:10]])) if ranked else 0.0,
                    "median_citations@10": float(np.median([cites[d] for d in ranked[:10]])) if ranked else 0.0}
                rows.setdefault(m, []).append(row)
                per_query_rows.append({"benchmark": bname, "method": m, "paper_id": pid} | row)
        frames = {m: pd.DataFrame(v) for m, v in rows.items()}
        summary = {m: {k: round(float(f[k].mean()), 4) for k in f.columns} for m, f in frames.items()}
        ref = frames[REFERENCE]
        paired = {m: {k: _paired(f[k].fillna(0).to_numpy(), ref[k].fillna(0).to_numpy())
                      for k in ("ndcg@10", "tail_ndcg@10")} for m, f in frames.items() if m != REFERENCE}
        lc = np.array(label_cites)
        results[bname] = {"n_queries": len(es["queries"]), "protocol": es["protocol"], "summary": summary,
                          "paired_vs_specter2": paired,
                          "labels": {"median_citations": int(np.median(lc)),
                                     "head_share": round(float(np.mean([c >= threshold for c in lc])), 4)}}
    out = {"experiment": EXPERIMENT, "run_at": utc_now(), "code_git_commit": git_commit(), "versions": r.versions(),
           "dense_models": {n: idx.manifest["model"] + "@" + idx.manifest["hf_revision"][:8] for n, idx in dense.items()},
           "settings": {"depth": DEPTH, "pool": POOL, "head_percentile": HEAD_PERCENTILE, "head_threshold": int(threshold),
                        "hybrid_weights": HYBRID_WEIGHTS, "time_aware": True},
           "benchmarks": results, "seconds": round(time.perf_counter() - t0, 1)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.DataFrame(per_query_rows).to_csv(out_dir / "per_query_metrics.csv", index=False)
    _report(out_dir, out)
    log.info("content_v1 written to %s", out_dir)
    return out


def _report(out_dir: Path, res: dict) -> None:
    L = ["# content_v1: content-first evaluation (direction A)", "",
         f"Dataset `{res['versions']['dataset_version']}` · time-aware · head = corpus top {100 - HEAD_PERCENTILE}% by "
         f"citations (≥ {res['settings']['head_threshold']}) · commit `{res['code_git_commit']}` · {res['run_at']}", ""]
    if res["dense_models"]:
        L += ["Dense models: " + ", ".join(f"`{n}` = {m}" for n, m in res["dense_models"].items()), ""]
    for bname, b in res["benchmarks"].items():
        L += [f"## {bname} ({b['n_queries']} queries){' — primary' if bname == 'survey_v1' else ''}", "",
              f"Labels: median {b['labels']['median_citations']} citations, {b['labels']['head_share']:.1%} in the head.", "",
              "| Method | " + " | ".join(REPORT_METRICS) + " | Δ tail NDCG@10 vs SPECTER2 [95% CI] |",
              "|---|" + "---|" * (len(REPORT_METRICS) + 1)]
        for m, s in sorted(b["summary"].items(), key=lambda kv: -kv[1]["tail_ndcg@10"]):
            p = b["paired_vs_specter2"].get(m, {}).get("tail_ndcg@10")
            delta = f"{p['diff']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]" if p else "reference"
            L.append(f"| {m} | " + " | ".join(f"{s[k]:.3f}" if k != "head_share@10" else f"{s[k]:.1%}"
                                             for k in REPORT_METRICS) + f" | {delta} |")
        L.append("")
    L += ["Sorted by long-tail NDCG@10, the primary metric. Read `head_share@10` next to it: the popularity "
          "control shows that standard NDCG can rise just by surfacing famous papers.", ""]
    (out_dir / "report.md").write_text("\n".join(L), encoding="utf-8")
