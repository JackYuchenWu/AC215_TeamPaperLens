"""Load the processed corpus produced by the data pipeline."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import Paths

log = logging.getLogger(__name__)

PAPER_COLUMNS = ["paper_id", "title", "abstract", "has_abstract", "text", "year", "venue",
                 "authors", "url", "oa_url", "n_in_corpus_references"]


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

        papers = pd.read_parquet(papers_path, columns=PAPER_COLUMNS)
        papers = papers.sort_values("paper_id", kind="stable").reset_index(drop=True)
        records = papers.drop(columns=["text"]).to_dict("records")
        for r in records:
            r["year"] = None if pd.isna(r["year"]) else int(r["year"])
            r["authors"] = list(r["authors"]) if r["authors"] is not None else []
            for col in ("venue", "url", "oa_url"):  # parquet nulls arrive as NaN/None
                if not isinstance(r[col], str) or not r[col]:
                    r[col] = None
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
