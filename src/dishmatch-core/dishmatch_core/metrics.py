"""Evaluation helpers shared by the processor (OCR recall) and training (ranking)."""

from __future__ import annotations

from difflib import SequenceMatcher

from .labels import normalize_name


def name_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize_name(a), normalize_name(b)).ratio()


def best_match(name: str, candidates: list[str]) -> tuple[str | None, float]:
    best, best_score = None, 0.0
    for c in candidates:
        s = name_similarity(name, c)
        if s > best_score:
            best, best_score = c, s
    return best, best_score


def recall_at_threshold(truth: list[str], predicted: list[str], threshold: float = 0.8) -> dict:
    """How many ground-truth dish names were recovered (fuzzy match) by the parser."""
    hits, misses = [], []
    for t in truth:
        m, s = best_match(t, predicted)
        (hits if s >= threshold else misses).append({"truth": t, "match": m, "score": round(s, 3)})
    extras = [p for p in predicted if best_match(p, truth)[1] < threshold]
    return {
        "recall": len(hits) / len(truth) if truth else 0.0,
        "precision": (len(predicted) - len(extras)) / len(predicted) if predicted else 0.0,
        "n_truth": len(truth),
        "n_predicted": len(predicted),
        "hits": hits,
        "misses": misses,
        "extras": extras,
    }


def rank_of_truth(ranking: list[str], truth: str, threshold: float = 0.8) -> int | None:
    """1-based rank of the first candidate matching the true name, or None."""
    for i, name in enumerate(ranking, start=1):
        if name_similarity(name, truth) >= threshold:
            return i
    return None


def summarize_ranks(ranks: list[int | None], ks: tuple[int, ...] = (1, 3, 5)) -> dict:
    n = len(ranks)
    out: dict = {"n": n}
    for k in ks:
        out[f"top{k}_acc"] = sum(1 for r in ranks if r is not None and r <= k) / n if n else 0.0
    out["mrr"] = sum(1.0 / r for r in ranks if r is not None) / n if n else 0.0
    out["not_in_candidates"] = sum(1 for r in ranks if r is None)
    return out
