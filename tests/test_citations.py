"""Citation validation (M4 criterion 2) and the evidence policy. Pure Python, no DB, no model."""

import uuid

import pytest

from backend.rag.citations import validate_answer
from backend.rag.evidence import check_evidence
from backend.retrieval.hits import ChunkHit
from backend.retrieval.service import RankedChunk
from tests.fakes import answer_json

C1, C2 = uuid.UUID(int=1), uuid.UUID(int=2)
SUPPLIED = {"S1": C1, "S2": C2}


def test_valid_answer_maps_labels_to_chunk_ids_in_citation_order() -> None:
    raw = answer_json("Use a space [S2]. Then deploy [S1][S2].", ["S2", "S1"])
    result = validate_answer(raw, SUPPLIED)
    assert result.abstain_reason is None
    assert result.answer == "Use a space [S2]. Then deploy [S1][S2]."
    assert result.cited_chunk_ids == [C2, C1]  # first appearance, no duplicates


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (answer_json("Made up [S9].", ["S9"]), "invalid_citation"),  # label never supplied
        (answer_json("Fine [S1] but also [S7].", ["S1"]), "invalid_citation"),  # inline only
        (answer_json("Fine [S1].", ["S1", "S3"]), "invalid_citation"),  # list only
        (answer_json("Cites a UUID.", [str(C1)]), "invalid_citation"),  # raw IDs aren't labels
        (answer_json("No sources given.", []), "missing_citation"),
        (answer_json("   ", ["S1"]), "missing_citation"),
        (answer_json("", [], abstained=True), "model_abstained"),
        (answer_json("Says something [S1].", ["S1"], abstained=True), "model_abstained"),
        ("The answer is 42 [S1].", "unparseable_output"),  # not JSON
        ('{"answer": "x [S1]"}', "unparseable_output"),  # fields missing
        ('{"answer": "x", "citations": "S1", "abstained": false}', "unparseable_output"),
        ("", "unparseable_output"),
    ],
)
def test_bad_output_becomes_a_safe_abstention(raw: str, reason: str) -> None:
    result = validate_answer(raw, SUPPLIED)
    assert result.abstain_reason == reason
    assert result.answer == "" and result.cited_chunk_ids == []


def test_labels_from_another_request_are_rejected() -> None:
    raw = answer_json("Valid elsewhere [S2].", ["S2"])
    assert validate_answer(raw, {"S1": C1}).abstain_reason == "invalid_citation"


# ---------- evidence policy ----------


def ranked(
    rank: int, *, keyword_rank: int | None = None, similarity: float | None = None
) -> RankedChunk:
    hit = ChunkHit(uuid.uuid4(), uuid.uuid4(), "s", None, "t", None, None, "text", 0.0)
    return RankedChunk(rank, hit, 0.0, keyword_rank, None if similarity is None else 1, similarity)


def test_no_context_abstains() -> None:
    decision = check_evidence([], min_similarity=0.6)
    assert (decision.sufficient, decision.reason) == (False, "no_results")


def test_a_keyword_match_is_enough() -> None:
    decision = check_evidence([ranked(1, keyword_rank=3, similarity=0.1)], min_similarity=0.6)
    assert (decision.sufficient, decision.reason) == (True, "keyword_match")


def test_semantic_similarity_must_reach_the_threshold() -> None:
    above = check_evidence(
        [ranked(1, similarity=0.4), ranked(2, similarity=0.6)], min_similarity=0.6
    )
    below = check_evidence([ranked(1, similarity=0.59)], min_similarity=0.6)
    assert (above.sufficient, above.reason, above.best_similarity) == (True, "semantic_match", 0.6)
    assert (below.sufficient, below.reason, below.best_similarity) == (
        False,
        "low_similarity",
        0.59,
    )
