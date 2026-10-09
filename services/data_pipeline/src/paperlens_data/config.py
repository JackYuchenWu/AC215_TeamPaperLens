"""Dataset definition and filesystem layout.

A dataset version is fully determined by `DatasetConfig`. Changing any field
(topics, years, size, ...) means the result is a new dataset and must get a new
`version` string, e.g. openalex_nlp_v2.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

OPENALEX_API = "https://api.openalex.org"

# OpenAlex topics (Computer Science > Artificial Intelligence) that make up the
# NLP core. T10028 is labeled "Topic Modeling" but in practice holds most
# transformer / LLM work (BERT, T5, GPT-3, LLaMA, ...).
NLP_TOPICS: dict[str, str] = {
    "T10181": "Natural Language Processing Techniques",
    "T10028": "Topic Modeling",
}

# Only the fields we use; keeps responses small and fast.
SELECT_FIELDS = (
    "id,doi,title,publication_year,publication_date,type,language,"
    "primary_location,open_access,authorships,abstract_inverted_index,"
    "referenced_works,cited_by_count,primary_topic"
)


@dataclass(frozen=True)
class DatasetConfig:
    version: str = "openalex_nlp_v1"
    topics: tuple[str, ...] = tuple(NLP_TOPICS)
    year_from: int = 2015
    year_to: int = 2026
    types: tuple[str, ...] = ("article", "conference-paper", "preprint")
    language: str = "en"
    max_papers: int = 20_000
    # Most-cited first: gives a dense, well-connected citation graph for a small
    # corpus. Known bias toward established papers (documented in the README).
    sort: str = "cited_by_count:desc"
    per_page: int = 100  # OpenAlex maximum
    min_abstract_words: int = 20
    min_title_dedup_chars: int = 20

    @property
    def api_filter(self) -> str:
        return ",".join(
            [
                f"primary_topic.id:{'|'.join(self.topics)}",
                f"publication_year:{self.year_from}-{self.year_to}",
                f"language:{self.language}",
                f"type:{'|'.join(self.types)}",
                "is_retracted:false",
            ]
        )

    def to_dict(self) -> dict:
        """JSON-normalized (tuples -> lists) so it compares equal to a config read back from a manifest."""
        d = asdict(self)
        d["api_filter"] = self.api_filter
        d["select"] = SELECT_FIELDS
        d["topic_names"] = {t: NLP_TOPICS.get(t, "") for t in self.topics}
        return json.loads(json.dumps(d))


@dataclass(frozen=True)
class Paths:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("PAPERLENS_DATA_DIR", "data")))
    log_dir: Path = field(default_factory=lambda: Path(os.environ.get("PAPERLENS_LOG_DIR", "logs")))

    def raw_dir(self, version: str) -> Path:
        return self.data_dir / "raw" / version

    def processed_dir(self, version: str) -> Path:
        return self.data_dir / "processed" / version

    def manifest_path(self, version: str) -> Path:
        return self.data_dir / "metadata" / f"{version}.json"
