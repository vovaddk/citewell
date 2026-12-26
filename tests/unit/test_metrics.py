import pytest

from retrieval import mrr, recall_at  # evals/retrieval.py


def test_recall_and_mrr() -> None:
    ranks = [1, 2, None, 10, 11]
    assert recall_at(ranks, 1) == 0.2
    assert recall_at(ranks, 3) == 0.4
    assert mrr(ranks) == pytest.approx((1 + 0.5 + 0.1) / 5)
