"""Reciprocal Rank Fusion: hand-computed scores, missing entries, ties, dedup (M3 criterion 1)."""

import uuid
from fractions import Fraction

import pytest

from backend.retrieval.rrf import reciprocal_rank_fusion

# Fixed IDs so tie-break order is known: A < B < C < D.
A, B, C, D = (uuid.UUID(int=i) for i in (1, 2, 3, 4))


def test_hand_computed_scores_and_order() -> None:
    fused = reciprocal_rank_fusion({"keyword": [A, B, C], "semantic": [B, D]}, k=60)

    # B: keyword rank 2 + semantic rank 1 = 1/62 + 1/61; A: 1/61; D: 1/62; C: 1/63.
    assert [h.chunk_id for h in fused] == [B, A, D, C]
    expected = {B: Fraction(1, 62) + Fraction(1, 61), A: Fraction(1, 61), D: Fraction(1, 62)}
    expected[C] = Fraction(1, 63)
    for hit in fused:
        # Each 1/(k+rank) term is a rounded float, so allow rounding error, nothing more.
        assert hit.score == pytest.approx(float(expected[hit.chunk_id]), rel=1e-12)
    assert dict(fused[0].ranks) == {"keyword": 2, "semantic": 1}


def test_missing_entries_contribute_zero() -> None:
    fused = reciprocal_rank_fusion({"keyword": [A], "semantic": [B, C]}, k=60)
    by_id = {h.chunk_id: h for h in fused}
    assert by_id[A].score == 1 / 61  # only in keyword: no semantic term at all
    assert dict(by_id[A].ranks) == {"keyword": 1}
    assert by_id[C].score == 1 / 62


def test_equal_scores_are_ordered_by_chunk_id() -> None:
    # A and B swap ranks between lists, so their scores are exactly equal.
    first = reciprocal_rank_fusion({"keyword": [B, A], "semantic": [A, B]})
    second = reciprocal_rank_fusion({"semantic": [B, A], "keyword": [A, B]})
    assert first[0].score == first[1].score
    assert [h.chunk_id for h in first] == [A, B]
    assert [h.chunk_id for h in second] == [A, B]  # input order changes nothing


def test_three_lists_tie_exactly_regardless_of_summation_order() -> None:
    lists = {"x": [A, B, C], "y": [B, C, A], "z": [C, A, B]}  # every chunk has ranks {1, 2, 3}
    fused = reciprocal_rank_fusion(lists)
    assert len({h.score for h in fused}) == 1
    assert [h.chunk_id for h in fused] == [A, B, C]


def test_chunk_in_both_lists_appears_once() -> None:
    fused = reciprocal_rank_fusion({"keyword": [A, B], "semantic": [A, B]})
    assert [h.chunk_id for h in fused] == [A, B]


def test_duplicate_in_one_list_counts_once_at_its_best_rank() -> None:
    fused = reciprocal_rank_fusion({"keyword": [A, B, A]}, k=60)
    by_id = {h.chunk_id: h for h in fused}
    assert len(fused) == 2
    assert by_id[A].score == 1 / 61
    assert dict(by_id[A].ranks) == {"keyword": 1}


def test_top_n_and_empty_input() -> None:
    assert len(reciprocal_rank_fusion({"keyword": [A, B, C, D]}, top_n=2)) == 2
    assert reciprocal_rank_fusion({"keyword": [], "semantic": []}) == []
    assert reciprocal_rank_fusion({}) == []


def test_k_changes_scores_not_single_list_order() -> None:
    small = reciprocal_rank_fusion({"keyword": [A, B]}, k=1)
    assert [h.score for h in small] == [1 / 2, 1 / 3]
    assert [h.chunk_id for h in small] == [A, B]
