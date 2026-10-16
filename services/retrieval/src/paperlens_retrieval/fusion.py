"""Reciprocal rank fusion (Cormack & Barber, 2009).

    RRF(d) = sum_i  w_i / (m + rank_i(d))        (rank is 1-based; m = 60)

Only ranks are used, so BM25 scores (unbounded) and cosines (in [-1, 1]) need no calibration.
The hybrid weights follow Basseri, Protopapas et al. (2026, arXiv:2610.15832): 0.6 for the dense
ranking, 0.4 for BM25. On our citation-prediction set this improves NDCG@10 over SPECTER2 by
+0.015 (paired 95% CI [+0.008, +0.023]); see experiments/bias_v1.
"""

from __future__ import annotations

from collections.abc import Sequence

RRF_M = 60
HYBRID_WEIGHTS = {"specter2": 0.6, "bm25": 0.4}


def rrf(ranked_lists: Sequence[tuple[Sequence[str], float]], m: int = RRF_M) -> list[tuple[str, float]]:
    """Fuse ranked id lists, each with a weight. Returns (id, score) sorted best first; ties keep
    the order in which ids were first seen, so the result is deterministic."""
    scores: dict[str, float] = {}
    for ids, weight in ranked_lists:
        for rank, pid in enumerate(ids, start=1):
            scores[pid] = scores.get(pid, 0.0) + weight / (m + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])
