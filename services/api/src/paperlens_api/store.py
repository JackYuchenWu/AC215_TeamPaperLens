"""In-memory store of search results, with expiry and opaque cursors.

Each search keeps only (paper_id, match_type, scores) for at most 100 papers; cards are built
from the corpus when a batch is served. Searches live in this process only, so a restart (or a
second API worker) loses them; the frontend then gets 404 search_not_found and searches again.
"""

from __future__ import annotations

import base64
import binascii
import json
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from .errors import ApiError


@dataclass(frozen=True)
class Hit:
    paper_id: str
    match_type: str                   # exact | related | retrieved
    semantic_similarity: float | None = None
    keyword_score: float | None = None
    reference: str | None = None      # seed_paper | query_text; None for exact matches


@dataclass
class StoredSearch:
    search_id: str
    created_at: float
    expires_at: float
    page_size: int
    query_info: dict
    hits: list[Hit]
    ranking_method: str | None
    index_versions: dict
    dataset_version: str
    query_truncated: bool
    empty_reason: str | None


def new_search_id(now: float) -> str:
    # creation time is embedded so an unknown id can be told apart as "expired" vs "never existed"
    return f"s_{int(now):x}_{secrets.token_hex(6)}"


def _created_at(search_id: str) -> float | None:
    parts = search_id.split("_")
    if len(parts) != 3 or parts[0] != "s":
        return None
    try:
        return float(int(parts[1], 16))
    except ValueError:
        return None


def encode_cursor(search_id: str, offset: int) -> str:
    raw = json.dumps({"s": search_id, "o": offset}, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode_cursor(cursor: str) -> tuple[str, int]:
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
        data = json.loads(raw)
        sid, offset = data["s"], data["o"]
        if not isinstance(sid, str) or not isinstance(offset, int) or isinstance(offset, bool) or offset < 1:
            raise ValueError
        return sid, offset
    except (ValueError, KeyError, TypeError, binascii.Error, UnicodeDecodeError):
        raise ApiError(422, "invalid_cursor", "cursor is not valid. Copy pagination.next_cursor unchanged.",
                       field="cursor") from None


class SearchStore:
    def __init__(self, ttl_seconds: int, capacity: int, clock: Callable[[], float] = time.time):
        self.ttl, self.capacity, self.clock = ttl_seconds, capacity, clock
        self._items: dict[str, StoredSearch] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._items)

    def _purge_expired(self, now: float) -> None:
        for sid in [sid for sid, s in self._items.items() if s.expires_at <= now]:
            del self._items[sid]

    def put(self, search: StoredSearch) -> None:
        with self._lock:
            if len(self._items) >= self.capacity:
                self._purge_expired(self.clock())
            if len(self._items) >= self.capacity:
                raise ApiError(503, "search_capacity_exceeded",
                               "Too many active searches. Try again in a few minutes.", retryable=True)
            self._items[search.search_id] = search

    def get(self, search_id: str) -> StoredSearch:
        now = self.clock()
        with self._lock:
            s = self._items.get(search_id)
            if s is not None and s.expires_at <= now:
                del self._items[search_id]
                s = None
        if s is not None:
            return s
        created = _created_at(search_id)
        if created is not None and created + self.ttl <= now:
            raise ApiError(410, "search_expired", "This search has expired. Start a new search.")
        raise ApiError(404, "search_not_found", "This search was not found. Start a new search.")
