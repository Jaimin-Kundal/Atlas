"""Parsing and validating the model's answer. USER-OWNED.

The model sees each context chunk under a short label (S1, S2, ...) instead of its UUID: short
labels are cheaper and far less likely to be mangled. The model must reply with JSON:

    {"answer": "... [S1] ... [S2]", "citations": ["S1", "S2"], "abstained": false}

Validation (any failure -> a safe abstention, never a partially trusted answer):
* the output parses as that JSON object                         else "unparseable_output"
* the model itself abstained                                     -> "model_abstained"
* the answer is non-empty and cites at least one label          else "missing_citation"
* every label, in `citations` AND inline [Sx] in the text, was
  actually supplied in this request's context                    else "invalid_citation"

A valid citation only proves the label exists in the context, NOT that the source supports
the claim. Support is checked by hand in the M6 answer-quality review.
"""

import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

INLINE_LABEL = re.compile(r"\[(S\d+)\]")


class AnswerPayload(BaseModel):
    """What the model must return; also sent to Gemini as the response JSON schema."""

    answer: str
    citations: list[str]
    abstained: bool


@dataclass(frozen=True)
class ValidatedAnswer:
    answer: str
    cited_chunk_ids: list[uuid.UUID]  # in order of first citation, no duplicates
    abstain_reason: str | None  # None means the answer is valid and may be shown


def source_label(position: int) -> str:
    """Label of the context chunk at 1-based `position`."""
    return f"S{position}"


def validate_answer(raw: str, supplied: Mapping[str, uuid.UUID]) -> ValidatedAnswer:
    """`supplied` maps each label shown to the model to its chunk ID (this request only)."""
    try:
        payload = AnswerPayload.model_validate_json(raw)
    except ValidationError:
        return _abstain("unparseable_output")

    if payload.abstained:
        return _abstain("model_abstained")
    answer = payload.answer.strip()
    labels = payload.citations + INLINE_LABEL.findall(answer)
    if not answer or not labels:
        return _abstain("missing_citation")
    if any(label not in supplied for label in labels):
        return _abstain("invalid_citation")

    ordered = list(dict.fromkeys(labels))  # dedup, keep first-appearance order
    return ValidatedAnswer(answer, [supplied[label] for label in ordered], None)


def _abstain(reason: str) -> ValidatedAnswer:
    return ValidatedAnswer("", [], reason)
