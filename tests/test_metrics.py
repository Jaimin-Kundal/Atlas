"""Metric unit tests against hand-computed examples (M6 acceptance criterion 1)."""

import math

import pytest

from evaluation.metrics import (
    bootstrap_ci,
    doc_ranking,
    mean,
    mrr_at,
    ndcg_at,
    percentile,
    recall_at,
)


def test_doc_ranking_keeps_each_documents_best_chunk_rank() -> None:
    # chunks from documents: d1 d1 d2 d1 d3 d2  ->  documents d1, d2, d3
    assert doc_ranking(["d1", "d1", "d2", "d1", "d3", "d2"]) == ["d1", "d2", "d3"]


def test_recall() -> None:
    ranked = ["a", "b", "c", "d", "e", "f"]
    assert recall_at(ranked, {"b", "f"}, 5) == 0.5  # b in top 5, f at rank 6
    assert recall_at(ranked, {"b", "f"}, 10) == 1.0
    assert recall_at(ranked, {"z"}, 10) == 0.0
    assert recall_at(["a"], ["a", "a"], 5) == 1.0  # duplicated gold IDs count once


def test_mrr_uses_the_first_relevant_rank_within_k() -> None:
    ranked = ["a", "b", "c"]
    assert mrr_at(ranked, {"c", "b"}) == 1 / 2
    assert mrr_at(ranked, {"a"}) == 1.0
    assert mrr_at(ranked, {"z"}) == 0.0
    assert mrr_at([f"d{i}" for i in range(12)], {"d10"}, k=10) == 0.0  # d10 is at rank 11


def test_ndcg_hand_computed() -> None:
    # One gold document at rank 3: DCG = 1/log2(4) = 0.5; IDCG = 1/log2(2) = 1 -> 0.5
    assert ndcg_at(["a", "b", "g"], {"g"}) == pytest.approx(0.5)
    # Two gold at ranks 1 and 3: DCG = 1 + 0.5 = 1.5; IDCG = 1 + 1/log2(3) = 1.6309 -> 0.9197
    expected = 1.5 / (1 + 1 / math.log2(3))
    assert ndcg_at(["g1", "x", "g2"], {"g1", "g2"}) == pytest.approx(expected)
    assert expected == pytest.approx(0.91972, abs=1e-5)
    assert ndcg_at(["g1", "g2"], {"g1", "g2"}) == pytest.approx(1.0)  # perfect ranking
    assert ndcg_at(["x", "y"], {"g"}) == 0.0


def test_ndcg_ideal_is_capped_at_k() -> None:
    gold = {f"g{i}" for i in range(12)}  # more gold docs than k
    assert ndcg_at([f"g{i}" for i in range(10)], gold, k=10) == pytest.approx(1.0)


def test_empty_gold_is_an_error_not_a_free_score() -> None:
    with pytest.raises(ValueError):
        recall_at(["a"], set(), 5)
    with pytest.raises(ValueError):
        ndcg_at(["a"], set())


def test_percentile_nearest_rank() -> None:
    values = [15.0, 20.0, 35.0, 40.0, 50.0]
    assert percentile(values, 50) == 35.0  # ceil(2.5) = 3rd value
    assert percentile(values, 95) == 50.0  # ceil(4.75) = 5th value
    assert percentile(values, 20) == 15.0  # ceil(1.0) = 1st value
    assert percentile([7.0], 95) == 7.0


def test_mean_and_bootstrap_interval() -> None:
    values = [0.0, 1.0] * 15  # 30 questions, mean 0.5
    assert mean(values) == 0.5
    low, high = bootstrap_ci(values)
    assert low < 0.5 < high
    assert low > 0.25 and high < 0.75  # roughly ±0.18 for n = 30
    assert bootstrap_ci(values) == (low, high)  # seeded: reproducible
    assert bootstrap_ci([0.7] * 30) == (0.7, 0.7)
