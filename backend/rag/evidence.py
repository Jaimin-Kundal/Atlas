"""Evidence policy: is the retrieved context worth sending to the LLM at all? USER-OWNED.

Runs BEFORE generation. Abstaining here costs nothing and leaks nothing: the model is never
called. The rule, in order:

1. No context chunks at all                          -> abstain ("no_results")
2. Some context chunk was found by keyword search    -> generate ("keyword_match")
   (FTS matches only if EVERY query term is in the chunk, so this is a meaningful signal)
3. Best cosine similarity >= min_similarity          -> generate ("semantic_match")
4. Otherwise                                          -> abstain ("low_similarity")

This is a cheap pre-filter, not a relevance judgement: passing it doesn't mean the context
answers the question. The model can still abstain, and citations are validated afterwards.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from backend.retrieval.service import RankedChunk


@dataclass(frozen=True)
class EvidenceDecision:
    sufficient: bool
    reason: str
    best_similarity: float | None  # recorded for calibration and the response


def check_evidence(context: Sequence[RankedChunk], *, min_similarity: float) -> EvidenceDecision:
    similarities = [c.similarity for c in context if c.similarity is not None]
    best = max(similarities, default=None)

    if not context:
        return EvidenceDecision(False, "no_results", best)
    if any(c.keyword_rank is not None for c in context):
        return EvidenceDecision(True, "keyword_match", best)
    if best is not None and best >= min_similarity:
        return EvidenceDecision(True, "semantic_match", best)
    return EvidenceDecision(False, "low_similarity", best)
