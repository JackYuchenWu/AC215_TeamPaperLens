"""Fake model clients and request helpers shared by the unit, integration, system and browser tests.

The fakes implement the same async interface as the real clients in api/clients (read_menu,
explain, judge, ask, score, healthy) and return canned, deterministic answers, so the whole
FastAPI app runs with no network, no GPU and no model weights.
"""

from __future__ import annotations

import io
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from api.config import Settings
from api.main import create_app
from api.pipeline import Components
from dishmatch_core.prompts import NONE_OPTION
from dishmatch_core.schemas import Explanation, MenuDocLLM

MENU_A = {"menu_language": "th", "currency": "THB", "cuisine_hint": "Thai",
          "items": [{"section": "Noodles", "name_original": "ผัดไทย", "name_english": "Pad Thai",
                     "description_visual": "thin rice noodles with shrimp and peanuts", "price": 120},
                    {"section": "Noodles", "name_original": "ราดหน้า", "name_english": "Rad Na",
                     "description_visual": "wide noodles under brown gravy", "price": 110},
                    {"section": "Drinks", "name_original": "ชาเย็น", "name_english": "Thai iced tea",
                     "description_visual": "orange iced tea", "price": 50, "is_food": False}]}


class FakeReader:
    name = "fake-reader"

    def __init__(self, docs: list[dict] | None = None, fail=False):
        self.docs = docs or [MENU_A]
        self.calls = 0
        self.fail = fail

    async def read_menu(self, jpeg: bytes) -> MenuDocLLM:
        self.calls += 1
        if self.fail:
            from api.errors import ModelUnavailable
            raise ModelUnavailable("reader down")
        return MenuDocLLM.model_validate(self.docs[(self.calls - 1) % len(self.docs)])

    async def explain(self, jpeg: bytes, user_prompt: str) -> Explanation:
        return Explanation(reason="Thin noodles with peanuts, not gravy.")

    async def judge(self, jpeg: bytes, candidates: list[tuple[str, str]]) -> dict[str, float]:
        """Gate: yes. Candidates: 0.8 to the option whose text contains 'Pad', the rest shared."""
        self.judge_calls = getattr(self, "judge_calls", 0) + 1
        ids = [cid for cid, _ in candidates]
        if ids == ["yes", "no"]:
            return {"yes": 0.97, "no": 0.03}
        fav = next((cid for cid, text in candidates if "Pad" in text), ids[0])
        rest = 0.2 / max(1, len(ids) - 1)
        return {cid: (0.8 if cid == fav else rest) for cid in ids}

    async def healthy(self) -> bool:
        return True


class FakeDecider:
    """Answers gate questions yes, prefers the candidate whose english name contains 'Pad'."""

    name = "fake-d1"

    def __init__(self, p_food=0.95, p_menu=0.9, none_prob=0.05):
        self.p_food, self.p_menu, self.none_prob = p_food, p_menu, none_prob
        self.calls: list[dict] = []

    async def ask(self, state: Any, questions: dict[str, dict], jpeg: bytes | None, set_size: int = 16) -> dict[str, Any]:
        self.calls.append(questions)
        out: dict[str, Any] = {}
        if "is_food" in questions:
            out["is_food"] = {"noul": self.p_food}
        if "is_menu" in questions:
            out["is_menu"] = {"noul": self.p_menu}
        match_ids = [q[len("match_"):] for q in questions if q.startswith("match_")]
        items = {i["id"]: i for i in (state or {}).get("items", [])} if isinstance(state, dict) else {}
        for cid in match_ids:
            out[f"match_{cid}"] = {"noul": 0.9 if "Pad" in items.get(cid, {}).get("name_english", "") else 0.2}
        if "dish" in questions:
            crit = questions["dish"]["criteria"]
            ids = [k for k in crit if k != NONE_OPTION]
            fav = next((k for k in ids if "Pad" in crit[k]), ids[0])
            rest = (1.0 - self.none_prob - 0.7) / max(1, len(ids) - 1)
            probs = {k: (0.7 if k == fav else rest) for k in ids}
            probs[NONE_OPTION] = self.none_prob
            out["dish"] = {"choice": max(probs, key=probs.get), "confidence": max(probs.values()), "probabilities": probs}
        return out

    async def healthy(self) -> bool:
        return True


class FakeScorer:
    """SigLIP-like: gate calls (3 prompts) favour food for the first image, menu for the rest;
    candidate calls give the text containing 'pad' a high sigmoid and the top softmax.

    ``classify(jpeg) -> "dish" | "menu"`` replaces the call-order rule for gate calls; a long-lived
    server (the system tests) needs it, because there the call count runs across requests."""

    name = "fake-scorer"

    def __init__(self, p_menu=0.9, p_food=0.9, fav_match=0.95, other_match=0.05, classify=None):
        self.p_menu, self.p_food, self.fav_match, self.other_match = p_menu, p_food, fav_match, other_match
        self.calls: list[list[str]] = []
        self._gate_calls = 0
        self.classify = classify

    async def score(self, jpeg: bytes, texts: list[str]) -> dict:
        self.calls.append(texts)
        if texts == FakeScorer.gate_prompts():
            self._gate_calls += 1
            is_dish = self.classify(jpeg) == "dish" if self.classify else self._gate_calls == 1
            p_food, p_menu = (self.p_food, 1 - self.p_food) if is_dish else (1 - self.p_menu, self.p_menu)
            rest = max(0.0, 1 - p_food - p_menu)
            return {"cosine": [0, 0, 0], "p_match": [p_menu, p_food, rest], "p_choice": [p_menu, p_food, rest],
                    "scale": 100.0, "bias": -16.0, "timing_ms": 1}
        p_match = [self.fav_match if "pad" in t else self.other_match for t in texts]
        n_fav = sum(1 for t in texts if "pad" in t) or 1
        n_other = len(texts) - n_fav
        p_choice = [(0.8 / n_fav) if "pad" in t else (0.2 / max(1, n_other)) for t in texts]
        return {"cosine": [0.2 if "pad" in t else 0.1 for t in texts], "p_match": p_match, "p_choice": p_choice,
                "scale": 100.0, "bias": -16.0, "timing_ms": 1}

    @staticmethod
    def gate_prompts() -> list[str]:
        from dishmatch_core.prompts import SCORER_GATE_PROMPTS
        return SCORER_GATE_PROMPTS

    async def healthy(self) -> bool:
        return True


def dish_or_menu(jpeg: bytes) -> str:
    """Stand-in for the SigLIP gate: tells a dish photo from a menu photo by size. The pipeline
    resizes the dish to at most 512 px (DISH_MAX_SIDE) and keeps menus up to 2048 px, and the menu
    sample is larger than 512 px, so a long side above 512 means a menu."""
    return "menu" if max(Image.open(io.BytesIO(jpeg)).size) > 512 else "dish"


def png(size: tuple[int, int] = (64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, format="PNG")
    return buf.getvalue()


def make_client(reader=None, decider=None, scorer=None, **env) -> tuple[TestClient, Components]:
    # the d1 tests below predate the scorer; they select DECISION_MODEL=d1 explicitly
    settings = Settings(**{"MODEL_BACKEND": "remote", "DECISION_MODEL": "d1", **env})
    comps = Components(settings=settings, reader=reader or FakeReader(), decider=decider or FakeDecider(),
                       scorer=scorer or FakeScorer())
    return TestClient(create_app(comps)), comps


def match_files(n_menus=1):
    menus = [("menu_images", (f"m{i}.png", png(), "image/png")) for i in range(n_menus)]
    return [("dish_image", ("d.png", png(), "image/png"))] + menus
