import pytest

from paperlens_retrieval.fusion import rrf


def test_rrf_rewards_agreement_between_lists():
    # B is 3rd and 1st; A is 1st in one list only; X and C are 2nd in one list each (a tie)
    fused = rrf([(["A", "X", "B"], 1.0), (["B", "C"], 1.0)])
    assert [d for d, _ in fused] == ["B", "A", "X", "C"]
    assert dict(fused)["B"] == pytest.approx(1 / 63 + 1 / 61)


def test_rrf_weights_and_determinism():
    dense_first = rrf([(["A", "B"], 0.6), (["B", "A"], 0.4)])
    assert [d for d, _ in dense_first] == ["A", "B"]
    tie = rrf([(["A"], 1.0), (["B"], 1.0)])
    assert [d for d, _ in tie] == ["A", "B"]  # equal scores keep first-seen order
    assert rrf([]) == []
