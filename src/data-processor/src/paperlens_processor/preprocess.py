"""Data processor step 1: raw OpenAlex works -> clean corpus + citation edges.

Steps (each step's row counts are recorded in the dataset manifest):
  1. normalize   reconstruct abstracts, clean HTML/whitespace, flatten metadata
  2. filter      drop records without a usable title and proceedings front matter
  3. dedup       by OpenAlex id, then DOI, then normalized title; duplicates are
                 merged into one record and citations are remapped to it
  4. abstracts   abstracts shorter than `min_abstract_words` count as missing;
                 such papers stay in the corpus (title-only retrieval path)
  5. citations   referenced_works -> (citing_id, cited_id) edges, flagged by
                 whether the cited paper is inside the corpus
"""

from __future__ import annotations

import html
import logging
import re
from collections import Counter
from typing import Iterable

import pandas as pd

from paperlens_data.config import DatasetConfig

log = logging.getLogger(__name__)

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_ABSTRACT_PREFIX_RE = re.compile(r"^(abstract|summary)\s*[:.\-–—]?\s*", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_FRONT_MATTER_RE = re.compile(r"^(proceedings of|front matter|table of contents|index$)", re.IGNORECASE)


def short_id(openalex_url: str | None) -> str | None:
    """'https://openalex.org/W2963403868' -> 'W2963403868'."""
    if not openalex_url:
        return None
    return openalex_url.rsplit("/", 1)[-1]


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    text = html.unescape(_TAG_RE.sub(" ", text))
    return _WS_RE.sub(" ", text).strip()


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """OpenAlex ships abstracts as {word: [positions]}; rebuild the plain text."""
    if not inverted_index:
        return ""
    positions: dict[int, str] = {}
    for word, idxs in inverted_index.items():
        for i in idxs:
            positions[i] = word
    text = " ".join(positions[i] for i in sorted(positions))
    return _ABSTRACT_PREFIX_RE.sub("", clean_text(text))


def normalize_title(title: str) -> str:
    return _NON_ALNUM_RE.sub("", title.lower())


def normalize_work(w: dict) -> dict:
    loc = w.get("primary_location") or {}
    source = loc.get("source") or {}
    oa = w.get("open_access") or {}
    topic = w.get("primary_topic") or {}
    doi = (w.get("doi") or "").lower().replace("https://doi.org/", "") or None
    pid = short_id(w.get("id"))
    return {
        "paper_id": pid,
        "doi": doi,
        "title": clean_text(w.get("title")),
        "abstract": reconstruct_abstract(w.get("abstract_inverted_index")),
        "year": w.get("publication_year"),
        "publication_date": w.get("publication_date"),
        "type": w.get("type"),
        "venue": source.get("display_name"),
        "authors": [
            a["author"]["display_name"]
            for a in (w.get("authorships") or [])
            if (a.get("author") or {}).get("display_name")
        ],
        "primary_topic": topic.get("display_name"),
        "primary_topic_id": short_id(topic.get("id")),
        "cited_by_count": w.get("cited_by_count") or 0,
        "is_oa": bool(oa.get("is_oa")),
        "oa_url": oa.get("oa_url"),
        "url": f"https://doi.org/{doi}" if doi else (loc.get("landing_page_url") or w.get("id")),
        "openalex_url": w.get("id"),
        "references": [short_id(r) for r in (w.get("referenced_works") or [])],
        # internal ("_") fields: become columns only for v2 configs (capture_links), so v1 output is unchanged
        "_language": w.get("language"),
        "_pdf_url": (w.get("best_oa_location") or {}).get("pdf_url") or loc.get("pdf_url"),
        "_doi_aliases": [],
    }


def _better(a: dict, b: dict) -> bool:
    """True if record `a` should be kept over duplicate `b`."""
    ka = (bool(a["abstract"]), a["cited_by_count"], len(a["references"]), -(a["year"] or 9999))
    kb = (bool(b["abstract"]), b["cited_by_count"], len(b["references"]), -(b["year"] or 9999))
    return ka > kb


def _dedup(records: list[dict], key_fn, stats_key: str, stats: Counter, alias: dict[str, str]) -> list[dict]:
    kept: dict[str, dict] = {}
    passthrough: list[dict] = []
    for r in records:
        key = key_fn(r)
        if key is None:
            passthrough.append(r)
            continue
        if key not in kept:
            kept[key] = r
            continue
        winner, loser = (r, kept[key]) if _better(r, kept[key]) else (kept[key], r)
        kept[key] = winner
        alias[loser["paper_id"]] = winner["paper_id"]
        # merge outgoing references so no citation information is lost
        winner["references"] = list(dict.fromkeys(winner["references"] + loser["references"]))
        winner["cited_by_count"] = max(winner["cited_by_count"], loser["cited_by_count"])
        # keep the merged copy's DOI(s) so a search by either version's DOI finds the kept paper
        for d in [loser["doi"], *loser["_doi_aliases"]]:
            if d and d != winner["doi"] and d not in winner["_doi_aliases"]:
                winner["_doi_aliases"].append(d)
        winner["_pdf_url"] = winner["_pdf_url"] or loser["_pdf_url"]
        stats[stats_key] += 1
    return list(kept.values()) + passthrough


def _resolve(pid: str, alias: dict[str, str]) -> str:
    seen = set()
    while pid in alias and pid not in seen:
        seen.add(pid)
        pid = alias[pid]
    return pid


def preprocess(raw_works: Iterable[dict], cfg: DatasetConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    stats: Counter = Counter()

    # 1. normalize
    records = [normalize_work(w) for w in raw_works]
    stats["raw_records"] = len(records)
    # write these counters even when 0, so the summary keeps the same keys (the frontend types it from the JSON)
    stats.update(dict.fromkeys(["dropped_no_title", "dropped_front_matter", "dup_same_doi", "dup_same_title",
                                "missing_abstract", "abstract_too_short"], 0))

    # 2. filter unusable records
    usable = []
    for r in records:
        if not r["paper_id"] or not r["title"]:
            stats["dropped_no_title"] += 1
        elif _FRONT_MATTER_RE.match(r["title"]):
            stats["dropped_front_matter"] += 1
        elif cfg.local_language and r["_language"] != cfg.local_language and not (
                r["_language"] is None and cfg.keep_missing_language):
            stats["dropped_other_language"] += 1
        else:
            if cfg.local_language and r["_language"] is None:
                stats["kept_missing_language"] += 1
            usable.append(r)

    # 3. dedup (id -> DOI -> normalized title), remember merged ids
    alias: dict[str, str] = {}
    recs = _dedup(usable, lambda r: r["paper_id"], "dup_same_openalex_id", stats, alias)
    recs = _dedup(recs, lambda r: r["doi"], "dup_same_doi", stats, alias)
    recs = _dedup(
        recs,
        lambda r: (t if len(t := normalize_title(r["title"])) >= cfg.min_title_dedup_chars else None),
        "dup_same_title",
        stats,
        alias,
    )

    # 4. abstract quality
    for r in recs:
        if r["abstract"] and len(r["abstract"].split()) < cfg.min_abstract_words:
            r["abstract"] = ""
            stats["abstract_too_short"] += 1
        r["has_abstract"] = bool(r["abstract"])
        if not r["has_abstract"]:
            stats["missing_abstract"] += 1
        r["text"] = f"{r['title']}. {r['abstract']}".strip() if r["abstract"] else r["title"]

    # 5. citation edges, remapping merged duplicates and dropping self-citations
    corpus_ids = {r["paper_id"] for r in recs}
    edges = []
    for r in recs:
        cited = {_resolve(c, alias) for c in r["references"] if c}
        cited.discard(r["paper_id"])
        r["n_references"] = len(cited)
        r["n_in_corpus_references"] = sum(c in corpus_ids for c in cited)
        edges.extend((r["paper_id"], c, c in corpus_ids) for c in sorted(cited))
        del r["references"]
        lang, pdf, aliases = r.pop("_language"), r.pop("_pdf_url"), r.pop("_doi_aliases")
        if cfg.capture_links:
            r["language"], r["pdf_url"], r["doi_aliases"] = lang, pdf, aliases

    citations = pd.DataFrame(edges, columns=["citing_id", "cited_id", "cited_in_corpus"])
    in_degree = citations.loc[citations.cited_in_corpus, "cited_id"].value_counts()

    papers = pd.DataFrame(recs)
    papers["n_in_corpus_citations"] = papers["paper_id"].map(in_degree).fillna(0).astype("int64")
    papers = papers.sort_values("paper_id", kind="stable").reset_index(drop=True)
    papers["year"] = papers["year"].astype("Int64")

    stats["final_papers"] = len(papers)
    stats["citation_edges_total"] = len(citations)
    stats["citation_edges_in_corpus"] = int(citations.cited_in_corpus.sum())
    summary = {
        **dict(stats),
        "pct_missing_abstract": round(100 * stats["missing_abstract"] / max(len(papers), 1), 2),
        "mean_references_per_paper": round(float(papers.n_references.mean()), 2),
        "mean_in_corpus_references_per_paper": round(float(papers.n_in_corpus_references.mean()), 2),
        "papers_with_ge5_in_corpus_references": int((papers.n_in_corpus_references >= 5).sum()),
        "papers_with_zero_in_corpus_links": int(
            ((papers.n_in_corpus_references == 0) & (papers.n_in_corpus_citations == 0)).sum()
        ),
        "year_distribution": {int(k): int(v) for k, v in papers.year.value_counts().sort_index().items()},
        "type_distribution": papers["type"].value_counts().to_dict(),
        "topic_distribution": papers["primary_topic"].value_counts().to_dict(),
        "open_access_pct": round(100 * float(papers.is_oa.mean()), 2),
    }
    log.info(
        "preprocess: %d raw -> %d papers (%.1f%% missing abstract); %d edges, %d in-corpus",
        stats["raw_records"], len(papers), summary["pct_missing_abstract"],
        len(citations), summary["citation_edges_in_corpus"],
    )
    return papers, citations, summary
