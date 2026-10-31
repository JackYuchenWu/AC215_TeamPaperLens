"""Turn OCR lines of a menu into a clean list of dish names.

Two interchangeable parsers:

* ``RuleBasedMenuParser`` - deterministic heuristics (prices, headers, descriptions).
  Fast, no model download, used as the baseline.
* ``LlmMenuParser`` - a small instruction-tuned language model (Qwen2.5-0.5B-Instruct by
  default) prompted to list dish names. This is the "small language model" from the proposal.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Protocol

log = logging.getLogger(__name__)

SECTION_HEADERS = {
    "menu", "starters", "starter", "appetizers", "appetizer", "mains", "main courses", "main course",
    "entrees", "entree", "desserts", "dessert", "sweets", "drinks", "beverages", "sides", "side dishes",
    "salads", "soups", "specials", "chef's specials", "today's specials", "breakfast", "brunch", "lunch",
    "dinner", "small plates", "large plates", "from the grill", "pasta", "pizza", "kids", "kids menu",
    "cocktails", "wine", "beer", "coffee", "tea", "sandwiches", "burgers", "seafood", "vegetarian",
}

NOISE_PATTERNS = [
    r"\bopen\b.*\b(daily|monday|tuesday|wednesday|thursday|friday|saturday|sunday|am|pm)\b",
    r"\b(street|st\.|avenue|ave\.|road|rd\.|blvd|suite)\b",
    r"\b(tel|phone|call|www\.|\.com|@)\b",
    r"\b(prices?|tax|gratuity|service charge|allerg|ask your server|ask about|thank you|welcome|established|est\.)\b",
    r"\b(vegan|gluten[- ]free|contains|may contain)\b$",
]

RESTAURANT_WORDS = r"\b(kitchen|bistro|grill|cafe|café|restaurant|house|table|tavern|diner|eatery|trattoria|cantina)\b|&"

PRICE_RE = re.compile(r"(?:[$€£]\s*\d+(?:[.,]\d{1,2})?|\b\d+(?:[.,]\d{2})\b|\b\d{1,3}\s*[$€£])")
LEADER_RE = re.compile(r"[\.\-_·•]{2,}")
BULLET_RE = re.compile(r"^\s*(?:[-*•·•]|\d+[\.\)])\s*")


def strip_price(text: str) -> str:
    text = PRICE_RE.sub(" ", text)
    text = LEADER_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip(" -:|")


class MenuParser(Protocol):
    name: str

    def extract(self, lines: list[str]) -> list[str]: ...


class RuleBasedMenuParser:
    name = "rules"

    def __init__(self, max_words: int = 6):
        self.max_words = max_words

    def _is_dish_line(self, text: str) -> bool:
        if not text or len(text) < 3:
            return False
        letters = sum(ch.isalpha() for ch in text)
        if letters < 3 or letters / max(len(text), 1) < 0.5:
            return False
        low = text.lower().strip(" :")
        if low in SECTION_HEADERS:
            return False
        if any(re.search(p, low) for p in NOISE_PATTERNS):
            return False
        words = text.split()
        if len(words) > self.max_words:
            return False  # too long: almost certainly a description
        if text[0].islower():
            return False  # descriptions start lower-case; dish names are capitalised
        if text.endswith(".") or text.count(",") >= 2:
            return False
        if text.isupper() and len(words) <= 2 and low.rstrip("s") in {h.rstrip("s") for h in SECTION_HEADERS}:
            return False
        return True

    def extract(self, lines: list[str]) -> list[str]:
        names: list[str] = []
        seen: set[str] = set()
        for idx, raw in enumerate(lines):
            text = BULLET_RE.sub("", raw)
            has_price = bool(PRICE_RE.search(text))
            text = strip_price(text)
            if idx == 0 and not has_price:
                continue  # first line of a menu is the restaurant name
            if not has_price and re.search(RESTAURANT_WORDS, text.lower()):
                continue
            if not self._is_dish_line(text):
                continue
            name = text.title() if text.isupper() else text
            key = name.lower()
            if key not in seen:
                seen.add(key)
                names.append(name)
        return names


class LlmMenuParser:
    name = "llm"

    PROMPT = (
        "Below is OCR text from a restaurant menu, one line per OCR line. "
        "List ONLY the dish names, one per line, in the order they appear. "
        "Ignore prices, section headers, descriptions, addresses and opening hours. "
        "Do not add anything else.\n\nMENU:\n{menu}\n\nDISH NAMES:"
    )

    def __init__(self, model_name: str | None = None, max_new_tokens: int = 256):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name or os.environ.get("LLM_PARSER_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
        self.max_new_tokens = max_new_tokens
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, torch_dtype=torch.float32)
        self.model.eval()
        log.info("LLM menu parser loaded: %s", self.model_name)

    def extract(self, lines: list[str]) -> list[str]:
        menu = "\n".join(l.strip() for l in lines if l.strip())
        messages = [
            {"role": "system", "content": "You extract dish names from restaurant menus."},
            {"role": "user", "content": self.PROMPT.format(menu=menu)},
        ]
        ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        with self._torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        text = self.tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        names, seen = [], set()
        for line in text.splitlines():
            name = strip_price(BULLET_RE.sub("", line)).strip()
            if 2 < len(name) <= 60 and name.lower() not in seen and name.lower() not in SECTION_HEADERS:
                seen.add(name.lower())
                names.append(name)
        return names


def get_menu_parser(name: str | None = None) -> MenuParser:
    name = (name or os.environ.get("MENU_PARSER", "rules")).lower()
    if name == "rules":
        return RuleBasedMenuParser()
    if name == "llm":
        try:
            return LlmMenuParser()
        except Exception as exc:  # noqa: BLE001
            log.warning("LLM parser unavailable (%s); falling back to rule-based parser", exc)
            return RuleBasedMenuParser()
    raise ValueError(f"Unknown MENU_PARSER={name!r} (expected 'rules' or 'llm')")
