"""Dataset definition and filesystem layout.

A dataset version is fully determined by `DatasetConfig`. Changing any field
(topics, years, size, ...) means the result is a new dataset and must get a new
`version` string, e.g. openalex_nlp_v2.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, replace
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


# Fields added for openalex_nlp_v2. Their default (None) means "v1 behaviour", and to_dict() leaves
# them out while None, so DatasetConfig() still equals the config stored in the v1 manifest and v1
# outputs stay byte-identical.
V2_FIELDS = ("local_language", "keep_missing_language", "capture_links")


@dataclass(frozen=True)
class DatasetConfig:
    version: str = "openalex_nlp_v1"
    topics: tuple[str, ...] = tuple(NLP_TOPICS)
    year_from: int = 2015
    year_to: int = 2026
    types: tuple[str, ...] = ("article", "conference-paper", "preprint")
    language: str | None = "en"       # filter in the API query; None = no API language filter
    max_papers: int | None = 20_000   # None = every matching work
    # v1: most-cited first gives a dense citation graph for a small corpus, but it is a popularity
    # filter (MS1 feedback). v2 pulls every matching work, so the order no longer selects papers.
    sort: str = "cited_by_count:desc"
    per_page: int = 100  # OpenAlex maximum
    min_abstract_words: int = 20
    min_title_dedup_chars: int = 20
    # ---- v2 ----
    local_language: str | None = None          # keep this language after download (e.g. "en")
    keep_missing_language: bool | None = None  # also keep works whose language OpenAlex does not know
    capture_links: bool | None = None          # PDF URL (best_oa_location) + DOI aliases of merged duplicates

    @property
    def api_filter(self) -> str:
        parts = [f"primary_topic.id:{'|'.join(self.topics)}",
                 f"publication_year:{self.year_from}-{self.year_to}"]
        if self.language:
            parts.append(f"language:{self.language}")
        parts += [f"type:{'|'.join(self.types)}", "is_retracted:false"]
        return ",".join(parts)

    @property
    def select(self) -> str:
        return SELECT_FIELDS + (",best_oa_location" if self.capture_links else "")

    def to_dict(self) -> dict:
        """JSON-normalized (tuples -> lists) so it compares equal to a config read back from a manifest."""
        d = asdict(self)
        for k in V2_FIELDS:
            if d[k] is None:
                del d[k]
        d["api_filter"] = self.api_filter
        d["select"] = self.select
        d["topic_names"] = {t: NLP_TOPICS.get(t, "") for t in self.topics}
        return json.loads(json.dumps(d))


# Named dataset versions. v2 answers the MS1 feedback (docs/ms1_feedback_response.md):
# no citation-count cutoff (that was a popularity filter), works with a missing language kept
# (the English filter silently dropped BERT and 89 other well-cited papers), PDF links and DOI aliases.
PROFILES: dict[str, DatasetConfig] = {
    "openalex_nlp_v1": DatasetConfig(),
    "openalex_nlp_v2": DatasetConfig(version="openalex_nlp_v2", language=None, max_papers=None,
                                     local_language="en", keep_missing_language=True, capture_links=True),
}


def config_for(version: str, max_papers: int | None = None) -> DatasetConfig:
    """The named profile for `version`; other names (dev runs) get v1 settings under that name."""
    base = PROFILES.get(version) or replace(PROFILES["openalex_nlp_v1"], version=version)
    return replace(base, max_papers=max_papers) if max_papers is not None else base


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
