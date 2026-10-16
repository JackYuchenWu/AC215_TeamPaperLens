"""Load the processed corpus produced by the data pipeline."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .config import Paths

log = logging.getLogger(__name__)

PAPER_COLUMNS = ["paper_id", "title", "abstract", "has_abstract", "text", "year", "venue",
                 "authors", "url", "oa_url", "n_in_corpus_references"]
# Metadata used by the API's details view. Optional so small test corpora don't need them.
OPTIONAL_COLUMNS = ["doi", "publication_date", "type", "primary_topic", "cited_by_count", "is_oa",
                    "n_references", "n_in_corpus_citations",
                    "pdf_url", "doi_aliases", "language"]   # dataset v2 onwards
_STR_COLUMNS = ("venue", "url", "oa_url", "doi", "publication_date", "type", "primary_topic", "pdf_url", "language")
_INT_COLUMNS = ("cited_by_count", "n_references", "n_in_corpus_references", "n_in_corpus_citations")

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_title(title: str) -> str:
    """Same normalization the data pipeline uses for title dedup: lowercase, alphanumerics only."""
    return _NON_ALNUM_RE.sub("", title.lower())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


@dataclass
class Corpus:
    papers: pd.DataFrame          # row order == index row order for every index
    records: list[dict]           # plain-python rows, used to build results
    id_to_row: dict[str, int]
    dataset_version: str
    papers_sha256: str
    _doi_index: dict[str, list[str]] | None = field(default=None, repr=False)
    _title_index: dict[str, list[str]] | None = field(default=None, repr=False)

    @classmethod
    def load(cls, paths: Paths, verify_hash: bool = False) -> "Corpus":
        papers_path = paths.processed_dir / "papers.parquet"
        if not papers_path.exists():
            raise FileNotFoundError(f"{papers_path} not found -- run the data pipeline first "
                                    "(python -m paperlens_data all)")
        manifest = json.loads(paths.dataset_manifest.read_text())
        expected = manifest["files"]["papers"]["sha256"]
        if verify_hash and (actual := sha256_file(papers_path)) != expected:
            raise RuntimeError(f"{papers_path} sha256 {actual} != manifest {expected}")

        available = set(pq.read_schema(papers_path).names)
        columns = PAPER_COLUMNS + [c for c in OPTIONAL_COLUMNS if c in available]
        papers = pd.read_parquet(papers_path, columns=columns)
        papers = papers.sort_values("paper_id", kind="stable").reset_index(drop=True)
        records = papers.drop(columns=["text"]).to_dict("records")
        for r in records:
            for col in OPTIONAL_COLUMNS:
                r.setdefault(col, None)
            r["year"] = None if pd.isna(r["year"]) else int(r["year"])
            r["authors"] = list(r["authors"]) if r["authors"] is not None else []
            for col in _STR_COLUMNS:  # parquet nulls arrive as NaN/None
                if not isinstance(r[col], str) or not r[col]:
                    r[col] = None
            for col in _INT_COLUMNS:
                r[col] = None if r[col] is None or pd.isna(r[col]) else int(r[col])
            r["is_oa"] = bool(r["is_oa"]) if r["is_oa"] is not None else r["oa_url"] is not None
            r["doi_aliases"] = [d for d in r["doi_aliases"]] if r["doi_aliases"] is not None else []
            r["abstract"] = r["abstract"] if isinstance(r["abstract"], str) else ""
        log.info("loaded corpus %s: %d papers", paths.dataset_version, len(papers))
        return cls(
            papers=papers,
            records=records,
            id_to_row={pid: i for i, pid in enumerate(papers.paper_id)},
            dataset_version=paths.dataset_version,
            papers_sha256=expected,
        )

    def __len__(self) -> int:
        return len(self.records)

    def get(self, paper_id: str) -> dict | None:
        row = self.id_to_row.get(paper_id)
        return None if row is None else self.records[row]

    def paper_doc_text(self, row: int, sep: str) -> str:
        """Text SPECTER2 embeds for a paper: title [SEP] abstract (official recipe)."""
        r = self.records[row]
        return f"{r['title']}{sep}{r['abstract']}" if r["abstract"] else r["title"]

    # ---- exact lookups (used by the API to resolve DOIs and exact titles) ----
    def _by_citations(self, ids: list[str]) -> list[str]:
        """Most-cited first, then id: a stable display order for multiple matches."""
        return sorted(ids, key=lambda pid: (-(self.get(pid)["cited_by_count"] or 0), pid))

    def find_by_doi(self, doi: str) -> list[str]:
        if self._doi_index is None:
            idx: dict[str, list[str]] = {}
            for r in self.records:
                # a merged duplicate's DOI (e.g. the arXiv version) resolves to the kept paper (v2 onwards)
                for d in {r["doi"], *r["doi_aliases"]} - {None}:
                    idx.setdefault(d.lower(), []).append(r["paper_id"])
            self._doi_index = {k: self._by_citations(v) for k, v in idx.items()}
        return list(self._doi_index.get(doi.lower(), []))

    def find_by_title(self, title: str) -> list[str]:
        if self._title_index is None:
            idx: dict[str, list[str]] = {}
            for r in self.records:
                if key := normalize_title(r["title"]):
                    idx.setdefault(key, []).append(r["paper_id"])
            self._title_index = {k: self._by_citations(v) for k, v in idx.items()}
        key = normalize_title(title)
        return list(self._title_index.get(key, [])) if key else []
