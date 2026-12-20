"""Retrieval metrics at DOCUMENT level (M6). USER-OWNED.

The search returns chunks; a question's gold answer is a set of documents. So the ranked chunk
list is first collapsed into a ranked document list (`doc_ranking`): each document takes the rank
of its BEST chunk, later chunks of the same document are dropped. Then, with binary relevance
(a document is relevant iff it is a gold document):

* Recall@k = |gold ∩ top-k documents| / |gold|
* MRR@k    = 1 / (rank of the first gold document), 0 if none is in the top k
* nDCG@k   = DCG@k / IDCG@k, DCG@k = Σ_{i=1..k} rel_i / log2(i + 1), and IDCG@k is the DCG of
             a perfect ranking (all gold documents first, up to k of them)

Aggregates: mean over questions, a seeded bootstrap 95% interval for that mean (with 30 test
questions the uncertainty is wide, and the interval shows it), and nearest-rank percentiles for
latency.
"""

import math
import random
from collections.abc import Collection, Sequence


def doc_ranking(chunk_doc_ids: Sequence[str]) -> list[str]:
    """Documents in order of their best-ranked chunk, each once."""
    return list(dict.fromkeys(chunk_doc_ids))


def recall_at(ranked_docs: Sequence[str], gold: Collection[str], k: int) -> float:
    if not gold:
        raise ValueError("a question needs at least one gold document")
    return len(set(ranked_docs[:k]) & set(gold)) / len(set(gold))


def mrr_at(ranked_docs: Sequence[str], gold: Collection[str], k: int = 10) -> float:
    for rank, doc in enumerate(ranked_docs[:k], start=1):
        if doc in gold:
            return 1 / rank
    return 0.0


def ndcg_at(ranked_docs: Sequence[str], gold: Collection[str], k: int = 10) -> float:
    if not gold:
        raise ValueError("a question needs at least one gold document")
    dcg = sum(
        1 / math.log2(rank + 1) for rank, doc in enumerate(ranked_docs[:k], start=1) if doc in gold
    )
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(set(gold)), k) + 1))
    return dcg / ideal


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean of no values")
    return math.fsum(values) / len(values)


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile: the smallest value with at least p% of values at or below it."""
    if not values or not 0 < p <= 100:
        raise ValueError("need values and 0 < p <= 100")
    ordered = sorted(values)
    return ordered[math.ceil(p / 100 * len(ordered)) - 1]


def bootstrap_ci(
    values: Sequence[float], *, resamples: int = 2000, level: float = 0.95, seed: int = 13
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean (resample questions with replacement)."""
    rng = random.Random(seed)  # noqa: S311 (reproducible statistics, not crypto)
    n = len(values)
    means = sorted(mean([values[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
    tail = (1 - level) / 2
    return means[int(tail * resamples)], means[math.ceil((1 - tail) * resamples) - 1]
