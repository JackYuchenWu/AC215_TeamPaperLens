"""Baseline evaluation: BM25 vs SPECTER2 on citation prediction, plus latency and sample queries.

Protocol (citation prediction, weak supervision from the citation graph):
  query    = a corpus paper with an abstract and >= MIN_IN_CORPUS_REFS references
             that are also in the corpus (title + abstract are the query text)
  relevant = the papers it cites that are in the corpus
  ranking  = top-100 from each method over the whole corpus, query paper excluded
  metrics  = Recall@5/10/100, NDCG@10, MAP@100, MRR@10 (mean, 95% bootstrap CI)
The query set is sampled once with a fixed seed and saved, so every method and
every later model (hybrid, reranker) is evaluated on exactly the same queries.
"""

from __future__ import annotations

import json
import logging
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from paperlens_retrieval.config import Paths
from paperlens_retrieval.retriever import PaperLensRetriever
from paperlens_retrieval.versioning import git_commit, utc_now

from .metrics import all_metrics, bootstrap_ci, ndcg_at_k, recall_at_k

log = logging.getLogger(__name__)

EVAL_SET_VERSION = "citation_pred_v1"
N_QUERIES = 500
MIN_IN_CORPUS_REFS = 5
SEED = 42
TOP_K = 100
METHODS = ("bm25", "specter2")

SAMPLE_QUERIES = [
    "retrieval augmented generation for scientific literature",
    "citation recommendation",
    "hallucination in large language models",
    "low-resource neural machine translation",
    "contrastive learning of sentence embeddings",
    "detecting hate speech on social media",
    "named entity recognition with BiLSTM-CRF",
    "evaluating factual consistency of abstractive summaries",
]


# ---------------------------------------------------------------- eval set
def _align_to_corpus(es: dict, papers: pd.DataFrame) -> dict:
    """A committed eval set may meet a re-pulled snapshot of the same dataset version (OpenAlex is
    live, so a few papers can differ). Drop query/relevant ids that are not in this corpus instead
    of crashing, and say so in the log and in the results."""
    ids = set(papers.paper_id)
    queries, n_dropped_rel = [], 0
    for q in es["queries"]:
        rel = [r for r in q["relevant"] if r in ids]
        n_dropped_rel += len(q["relevant"]) - len(rel)
        if q["paper_id"] in ids and rel:
            queries.append({**q, "relevant": rel})
    n_dropped_q = len(es["queries"]) - len(queries)
    if n_dropped_q or n_dropped_rel:
        log.warning("eval set %s does not fully match this corpus snapshot: dropped %d queries and %d "
                    "relevant ids not in the corpus", es["eval_set_version"], n_dropped_q, n_dropped_rel)
    return {**es, "queries": queries,
            "alignment": {"queries_dropped": n_dropped_q, "relevant_ids_dropped": n_dropped_rel}}


def build_eval_set(paths: Paths, papers: pd.DataFrame) -> dict:
    """Load the committed eval set for this dataset version, or sample a new one.

    The saved file -- not the seed -- is what makes runs comparable: re-sampling on a slightly
    different snapshot picks mostly different queries (Docker Test B: 10,622 vs 10,621 eligible
    papers -> only 71 of 500 queries in common), so always keep and reuse the committed file.
    """
    # one file per (eval set version, dataset version), so a dev dataset never overwrites the real one
    out = paths.experiments_dir / "eval_sets" / f"{EVAL_SET_VERSION}__{paths.dataset_version}.json"
    if out.exists():
        es = json.loads(out.read_text())
        if es["dataset_version"] == paths.dataset_version:
            log.info("reusing eval set %s (%d queries)", out, len(es["queries"]))
            return _align_to_corpus(es, papers)

    cites = pd.read_parquet(paths.processed_dir / "citations.parquet")
    cites = cites[cites.cited_in_corpus]
    refs = cites.groupby("citing_id")["cited_id"].apply(sorted)

    eligible = papers[papers.has_abstract & (papers.n_in_corpus_references >= MIN_IN_CORPUS_REFS)]
    sample = eligible.sample(n=min(N_QUERIES, len(eligible)), random_state=SEED).sort_values("paper_id")
    es = {
        "eval_set_version": EVAL_SET_VERSION,
        "dataset_version": paths.dataset_version,
        "protocol": "citation prediction: query = title+abstract of a corpus paper; "
                    "relevant = its in-corpus references; query paper excluded from results",
        "seed": SEED,
        "min_in_corpus_refs": MIN_IN_CORPUS_REFS,
        "n_eligible": int(len(eligible)),
        "created_at": utc_now(),
        "queries": [{"paper_id": pid, "year": int(y), "relevant": refs[pid]}
                    for pid, y in zip(sample.paper_id, sample.year)],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(es, indent=1))
    log.info("built eval set %s: %d queries from %d eligible papers", out, len(es["queries"]), len(eligible))
    return es


# ---------------------------------------------------------------- expert-curated eval set (surveys)
SURVEY_SET_VERSION = "survey_v1"
SURVEY_MIN_IN_CORPUS_REFS = 10
SURVEY_MIN_REFS = 40
# Survey / review papers by title. "a ... review", "review of/on", ": review" are surveys; product or
# peer "reviews" (sentiment analysis data) and review-generation papers are not.
SURVEY_TITLE_RE = (r"\b(?:survey|overview|tutorial|systematic (?:literature )?review|literature review"
                   r"|(?:a|an)\s+(?:\w+[\s-]+){0,3}review)\b|\breview (?:of|on)\b|:\s*a?\s*review\b")
NOT_SURVEY_RE = r"\b(?:peer review|reviews\b|review(?:er)? (?:generation|summarization|helpfulness|rating))"


def build_survey_set(paths: Paths, papers: pd.DataFrame) -> dict:
    """Expert-curated benchmark: a survey's title + abstract is the query, the papers it cites inside
    the corpus are relevant. Survey authors choose references deliberately for a whole topic, which is
    closer to "related papers" than an ordinary paper's citations (cf. Basseri, Protopapas et al. 2026,
    who use review papers as ground truth). Committed per dataset version like citation_pred_v1."""
    out = paths.experiments_dir / "eval_sets" / f"{SURVEY_SET_VERSION}__{paths.dataset_version}.json"
    if out.exists():
        es = json.loads(out.read_text())
        if es["dataset_version"] == paths.dataset_version:
            log.info("reusing eval set %s (%d queries)", out, len(es["queries"]))
            return _align_to_corpus(es, papers)

    cites = pd.read_parquet(paths.processed_dir / "citations.parquet")
    refs = cites[cites.cited_in_corpus].groupby("citing_id")["cited_id"].apply(sorted)
    is_survey = (papers.title.str.contains(SURVEY_TITLE_RE, case=False, regex=True)
                 & ~papers.title.str.contains(NOT_SURVEY_RE, case=False, regex=True))
    chosen = papers[is_survey & papers.has_abstract & (papers.n_in_corpus_references >= SURVEY_MIN_IN_CORPUS_REFS)
                    & (papers.n_references >= SURVEY_MIN_REFS)].sort_values("paper_id")
    es = {
        "eval_set_version": SURVEY_SET_VERSION,
        "dataset_version": paths.dataset_version,
        "protocol": "expert-curated: query = title+abstract of a survey paper; relevant = the papers it "
                    "cites inside the corpus; query paper excluded from results",
        "selection": {"title_regex": SURVEY_TITLE_RE, "not_regex": NOT_SURVEY_RE,
                      "min_in_corpus_refs": SURVEY_MIN_IN_CORPUS_REFS, "min_refs": SURVEY_MIN_REFS},
        "n_eligible": int(len(chosen)),
        "created_at": utc_now(),
        "queries": [{"paper_id": pid, "year": int(y), "title": t, "relevant": refs[pid]}
                    for pid, y, t in zip(chosen.paper_id, chosen.year, chosen.title)],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(es, indent=1))
    log.info("built eval set %s: %d survey queries", out, len(es["queries"]))
    return es


# ---------------------------------------------------------------- retrieval quality
def evaluate_quality(r: PaperLensRetriever, out_dir: Path) -> dict:
    es = build_eval_set(r.paths, r.corpus.papers)
    rows, ranked = [], {m: {} for m in METHODS}
    t0 = time.perf_counter()
    for i, q in enumerate(es["queries"]):
        rel = set(q["relevant"])
        for m in METHODS:
            ids = [x["paper_id"] for x in r.search_by_paper(q["paper_id"], m, TOP_K)]
            ranked[m][q["paper_id"]] = ids
            rows.append({"paper_id": q["paper_id"], "year": q["year"], "n_relevant": len(rel),
                         "method": m, **all_metrics(ids, rel)})
        if (i + 1) % 100 == 0:
            log.info("evaluated %d/%d queries (%.0fs)", i + 1, len(es["queries"]), time.perf_counter() - t0)
    per_query = pd.DataFrame(rows)
    per_query.to_csv(out_dir / "per_query_metrics.csv", index=False)

    metric_cols = [c for c in per_query.columns if "@" in c]
    summary = {}
    for m in METHODS:
        d = per_query[per_query.method == m]
        summary[m] = {c: {"mean": round(float(d[c].mean()), 4),
                          "ci95": [round(x, 4) for x in bootstrap_ci(d[c].to_numpy())]} for c in metric_cols}

    # Complementarity: how different are the two candidate lists?
    union_recall, overlap10, wins = [], [], {"bm25": [], "specter2": []}
    r50 = {"bm25": [], "specter2": []}
    for q in es["queries"]:
        rel, pid = set(q["relevant"]), q["paper_id"]
        b, s = ranked["bm25"][pid], ranked["specter2"][pid]
        r50["bm25"].append(recall_at_k(b, rel, 50))
        r50["specter2"].append(recall_at_k(s, rel, 50))
        union_recall.append(len(rel & (set(b[:50]) | set(s[:50]))) / len(rel))
        overlap10.append(len(set(b[:10]) & set(s[:10])) / 10)
        nb, ns = ndcg_at_k(b, rel, 10), ndcg_at_k(s, rel, 10)
        if nb > ns:
            wins["bm25"].append((nb - ns, pid))
        elif ns > nb:
            wins["specter2"].append((ns - nb, pid))
    complementarity = {
        "recall@50_bm25": round(float(np.mean(r50["bm25"])), 4),
        "recall@50_specter2": round(float(np.mean(r50["specter2"])), 4),
        "recall@100_bm25": summary["bm25"]["recall@100"]["mean"],
        "recall@100_specter2": summary["specter2"]["recall@100"]["mean"],
        "recall_union_top50_each": round(float(np.mean(union_recall)), 4),
        "mean_top10_overlap": round(float(np.mean(overlap10)), 4),
        "ndcg@10_per_query_bm25_wins": len(wins["bm25"]),
        "ndcg@10_per_query_specter2_wins": len(wins["specter2"]),
        "ndcg@10_per_query_ties": len(es["queries"]) - len(wins["bm25"]) - len(wins["specter2"]),
    }

    # Breakdown by query publication year
    per_query["year_bucket"] = pd.cut(per_query.year, [0, 2017, 2020, 2030], labels=["<=2017", "2018-2020", ">=2021"])
    by_year = (per_query.groupby(["year_bucket", "method"], observed=True)[["recall@10", "ndcg@10"]]
               .mean().round(4).reset_index())
    by_year_counts = per_query[per_query.method == "bm25"].year_bucket.value_counts().to_dict()

    examples = {m: [_example(r, pid, set(next(q["relevant"] for q in es["queries"] if q["paper_id"] == pid)),
                             ranked) for _, pid in sorted(w, reverse=True)[:3]] for m, w in wins.items()}
    return {"eval_set": {k: v for k, v in es.items() if k != "queries"} | {"n_queries": len(es["queries"])},
            "summary": summary, "complementarity": complementarity,
            "by_query_year": by_year.to_dict("records"),
            "by_query_year_counts": {str(k): int(v) for k, v in by_year_counts.items()},
            "examples_where_method_wins": examples,
            "eval_seconds": round(time.perf_counter() - t0, 1)}


def _example(r: PaperLensRetriever, pid: str, rel: set[str], ranked: dict) -> dict:
    def short(ids):
        return [{"title": r.get_paper(i)["title"][:90], "relevant": i in rel} for i in ids[:5]]
    return {"query_paper": r.get_paper(pid)["title"], "n_relevant": len(rel),
            "bm25_top5": short(ranked["bm25"][pid]), "specter2_top5": short(ranked["specter2"][pid])}


# ---------------------------------------------------------------- latency
def runtime() -> str:
    """'docker' inside a container, else the host OS -- latency differs between the two."""
    return "docker" if Path("/.dockerenv").exists() else platform.system().lower()


def latency_label(lat: dict) -> str:
    return f"{lat['device']}_{lat.get('runtime', 'unknown')}"


def _pct(xs: list[float]) -> dict:
    xs = sorted(xs)
    return {"n": len(xs), "mean_ms": round(statistics.mean(xs), 2),
            "p50_ms": round(xs[len(xs) // 2], 2), "p95_ms": round(xs[min(len(xs) - 1, int(0.95 * len(xs)))], 2)}


def measure_latency(r: PaperLensRetriever, n_paper_queries: int = 100) -> dict:
    es = build_eval_set(r.paths, r.corpus.papers)
    paper_queries = []
    for q in es["queries"][:n_paper_queries]:
        p = r.get_paper(q["paper_id"])
        paper_queries.append(f"{p['title']}. {p['abstract']}")
    short_queries = SAMPLE_QUERIES * 3

    for q in short_queries[:3]:  # warm-up (CUDA kernels, caches)
        r.search_bm25(q, 10)
        r.search_specter2(q, 10)

    out = {"device": r.specter2.encoder.device, "runtime": runtime(),
           "torch_threads": torch.get_num_threads(), "k": 10}
    for name, queries in (("short_query", short_queries), ("title_abstract_query", paper_queries)):
        for m, fn in (("bm25", r.search_bm25), ("specter2", r.search_specter2)):
            times = []
            for q in queries:
                t = time.perf_counter()
                fn(q, 10)
                times.append(1000 * (time.perf_counter() - t))
            out[f"{m}/{name}"] = _pct(times)
    log.info("latency (%s): %s", latency_label(out), json.dumps({k: v for k, v in out.items() if "/" in k}))
    return out


# ---------------------------------------------------------------- sample queries (end-to-end evidence)
def sample_queries(r: PaperLensRetriever, k: int = 5) -> list[dict]:
    return [{"query": q, "bm25": r.search_bm25(q, k), "specter2": r.search_specter2(q, k)} for q in SAMPLE_QUERIES]


def sample_queries_markdown(samples: list[dict]) -> str:
    lines = ["# Sample queries: BM25 vs SPECTER2 (top 5)", ""]
    for s in samples:
        lines += [f"## \"{s['query']}\"", "", "| # | BM25 | score | SPECTER2 | score |", "|---|---|---|---|---|"]
        for i in range(max(len(s["bm25"]), len(s["specter2"]))):
            b = s["bm25"][i] if i < len(s["bm25"]) else None
            v = s["specter2"][i] if i < len(s["specter2"]) else None
            cell = lambda x: (f"{x['title'][:70]} ({x['year']})".replace("|", "/"), f"{x['score']:.3f}") if x else ("", "")
            lines.append(f"| {i + 1} | {cell(b)[0]} | {cell(b)[1]} | {cell(v)[0]} | {cell(v)[1]} |")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- report
def write_report(out_dir: Path, results: dict) -> None:
    s, c = results["quality"]["summary"], results["quality"]["complementarity"]
    metrics = list(s["bm25"])
    lines = [
        "# Baseline retrieval experiment (MS2)", "",
        f"- Dataset: `{results['versions']['dataset_version']}` ({results['versions']['num_papers']} papers)",
        f"- Indexes: `{results['versions']['bm25_index']}`, `{results['versions']['specter2_index']}`",
        f"- Eval set: `{results['quality']['eval_set']['eval_set_version']}` -- "
        f"{results['quality']['eval_set']['n_queries']} queries, seed {SEED}. "
        f"{results['quality']['eval_set']['protocol']}",
        f"- Code commit: `{results['code_git_commit']}`  |  run at {results['run_at']}", "",
        "## Retrieval quality (mean, 95% bootstrap CI)", "",
        "| Method | " + " | ".join(metrics) + " |", "|---|" + "---|" * len(metrics),
    ]
    for m in METHODS:
        lines.append(f"| {m} | " + " | ".join(
            f"{s[m][x]['mean']:.3f} [{s[m][x]['ci95'][0]:.3f}, {s[m][x]['ci95'][1]:.3f}]" for x in metrics) + " |")
    lines += ["", "## Complementarity (motivates hybrid candidate generation in MS3)", ""]
    lines += [f"- {k}: **{v}**" for k, v in c.items()]
    lines += ["", "## By query publication year (recall@10 / ndcg@10)", "",
              "| Years | Method | recall@10 | ndcg@10 |", "|---|---|---|---|"]
    lines += [f"| {d['year_bucket']} | {d['method']} | {d['recall@10']:.3f} | {d['ndcg@10']:.3f} |"
              for d in results["quality"]["by_query_year"]]
    latencies = {latency_label(results["latency"]): results["latency"]}
    for f in sorted(out_dir.glob("latency_*.json")):  # other devices/runtimes, e.g. `latency --device cpu`
        lat = json.loads(f.read_text())
        latencies.setdefault(latency_label(lat), lat)
    lines += ["", "## Latency per query (k=10, in-process, excludes HTTP)", "",
              "| Device_runtime | Method / query type | mean ms | p50 ms | p95 ms |", "|---|---|---|---|---|"]
    for dev, L in latencies.items():
        lines += [f"| {dev} | {k} | {v['mean_ms']} | {v['p50_ms']} | {v['p95_ms']} |" for k, v in L.items() if "/" in k]
    lines += ["", "## Largest per-query wins (NDCG@10 gap); ✓ = cited by the query paper", ""]
    for m, exs in results["quality"]["examples_where_method_wins"].items():
        for e in exs:
            lines.append(f"- **{m} wins** on *{e['query_paper']}* ({e['n_relevant']} relevant)")
            for other in METHODS:
                hits = "".join("✓" if x["relevant"] else "·" for x in e[f"{other}_top5"])
                lines.append(f"  - {other} top-5 hits: `{hits}`")
    lines += ["", "See `notes.md` for interpretation and next steps.", ""]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
