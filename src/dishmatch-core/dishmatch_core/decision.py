"""Pure decision logic: parse the decision model's answers, rank, choose, abstain.

Everything here is deterministic and unit-tested; the backend only wires it to the model server.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dishmatch_core.prompts import NONE_OPTION
from dishmatch_core.schemas import Candidate, Decision, RankedItem

SHORTLIST_SIZE = 8          # candidates kept after pass 1 when there are more than SINGLE_PASS_MAX
SINGLE_PASS_MAX = 16        # up to this many candidates, match + choice go in one call


@dataclass(frozen=True)
class Thresholds:
    tau_none: float = 0.5
    tau_match: float = 0.3


def _prob(x: Any) -> float:
    try:
        return min(1.0, max(0.0, float(x)))
    except (TypeError, ValueError):
        return 0.0


def parse_match_answers(answers: dict[str, Any], ids: list[str]) -> dict[str, float]:
    """``answers['match_<id>']['noul']`` is P(yes). Missing answers count as 0."""
    out = {}
    for cid in ids:
        a = answers.get(f"match_{cid}") or {}
        out[cid] = _prob(a.get("noul", a.get("probability", 0.0)))
    return out


def parse_choice_answer(answers: dict[str, Any], ids: list[str]) -> tuple[dict[str, float], str | None, float]:
    """Returns (P(choice) per id incl. NONE_OPTION, chosen id or None, confidence)."""
    a = answers.get("dish") or {}
    raw = a.get("probabilities") or {}
    probs: dict[str, float] = {}
    if isinstance(raw, dict):
        probs = {str(k): _prob(v) for k, v in raw.items()}
    elif isinstance(raw, list):  # defensive: list aligned with ids + none
        keys = [*ids, NONE_OPTION]
        probs = {k: _prob(v) for k, v in zip(keys, raw)}
    for cid in ids:
        probs.setdefault(cid, 0.0)
    probs.setdefault(NONE_OPTION, 0.0)
    choice = a.get("choice")
    choice = str(choice) if choice is not None else None
    if choice is not None and choice not in probs:
        choice = None
    if choice is None and probs:
        choice = max(probs, key=probs.get)
    confidence = _prob(a.get("confidence", probs.get(choice, 0.0) if choice else 0.0))
    return probs, choice, confidence


def shortlist(p_match: dict[str, float], k: int = SHORTLIST_SIZE) -> list[str]:
    return [cid for cid, _ in sorted(p_match.items(), key=lambda kv: kv[1], reverse=True)[:k]]


def rank(cands: list[Candidate], p_match: dict[str, float], p_choice: dict[str, float]) -> list[RankedItem]:
    """Sort by P(choice) desc (the competition among candidates), ties by P(match) desc.

    P(choice) is sharp and comparable across items; the independent yes/no P(match) is kept for
    abstention and display but is not calibrated (visually similar dishes score 0.3-0.5).
    Items outside the two-pass shortlist have P(choice)=0 and fall back to their P(match) order.
    """
    order = sorted(cands, key=lambda c: (p_choice.get(c.id, 0.0), p_match.get(c.id, 0.0)), reverse=True)
    return [
        RankedItem(id=c.id, menu_index=c.menu_index, name_original=c.name_original, name_english=c.name_english,
                   description_visual=c.description_visual, section=c.section, price=c.price, currency=c.currency,
                   p_match=p_match.get(c.id, 0.0), p_choice=p_choice.get(c.id, 0.0), rank=i + 1)
        for i, c in enumerate(order)
    ]


def decide(ranked: list[RankedItem], p_choice: dict[str, float], choice: str | None, confidence: float,
           thresholds: Thresholds) -> Decision:
    p_none = p_choice.get(NONE_OPTION, 0.0)
    by_id = {r.id: r for r in ranked}
    winner_id = choice if choice in by_id else None
    if winner_id is None:  # choice was "none" or unknown: fall back to the best P(choice) among candidates
        candidates_only = {k: v for k, v in p_choice.items() if k in by_id}
        winner_id = max(candidates_only, key=candidates_only.get) if candidates_only else (ranked[0].id if ranked else None)
        confidence = p_choice.get(winner_id, 0.0) if winner_id else 0.0
    p_match_winner = by_id[winner_id].p_match if winner_id else 0.0
    abstained = (not ranked) or p_none > thresholds.tau_none or p_match_winner < thresholds.tau_match \
        or (choice == NONE_OPTION and p_none >= max(p_choice.get(winner_id, 0.0), 0.0))
    return Decision(winner_id=None if abstained else winner_id, confidence=confidence, abstained=abstained,
                    p_none=p_none, reason=None)
