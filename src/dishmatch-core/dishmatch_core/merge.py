"""Turn the parsed menus into one candidate list."""

from __future__ import annotations

import re
import unicodedata

from dishmatch_core.schemas import Candidate, MenuDoc

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_name(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _PUNCT_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def build_candidates(menus: list[MenuDoc]) -> list[Candidate]:
    """Food items from all menus, deduplicated by normalized original name (first wins)."""
    seen: set[str] = set()
    out: list[Candidate] = []
    for menu in menus:
        for item in menu.items:
            if not item.is_food:
                continue
            key = normalize_name(item.name_original) or normalize_name(item.name_english)
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(Candidate(menu_index=menu.menu_index, **item.model_dump()))
    return out


def menu_context(menus: list[MenuDoc]) -> tuple[str | None, str | None]:
    """(cuisine_hint, menu_language) taken from the first menu that provides them."""
    cuisine = next((m.cuisine_hint for m in menus if m.cuisine_hint), None)
    language = next((m.menu_language for m in menus if m.menu_language and m.menu_language != "und"), None)
    return cuisine, language
