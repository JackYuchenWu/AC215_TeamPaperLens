import math

import pytest

from paperlens_retrieval.metrics import average_precision, ndcg_at_k, recall_at_k, reciprocal_rank

RANKED = ["a", "x", "b", "y", "z"]
REL = {"a", "b", "c"}


def test_recall():
    assert recall_at_k(RANKED, REL, 1) == pytest.approx(1 / 3)
    assert recall_at_k(RANKED, REL, 5) == pytest.approx(2 / 3)
    assert recall_at_k(RANKED, set(), 5) == 0.0


def test_ndcg():
    dcg = 1 + 1 / math.log2(4)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKED, REL, 5) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["a", "b", "c"], REL, 3) == pytest.approx(1.0)


def test_average_precision_divides_by_all_relevant():
    # hits at ranks 1 and 3 -> (1/1 + 2/3) / 3 relevant
    assert average_precision(RANKED, REL, 100) == pytest.approx((1 + 2 / 3) / 3)


def test_mrr():
    assert reciprocal_rank(["x", "y", "b"], REL, 10) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x"], REL, 10) == 0.0
