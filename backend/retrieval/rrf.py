"""Reciprocal Rank Fusion. USER-OWNED.

    score(chunk) = sum over the lists that contain the chunk of 1 / (k + rank)

* rank is 1-based; a list that does not contain the chunk adds nothing (contributes 0).
* Only ranks are used, never the lists' own scores: ts_rank_cd and cosine similarity are on
  different scales and can't be compared.
* k = 60 (the original paper's value) flattens the curve: rank 1 vs rank 2 is 1/61 vs 1/62, so
  one list can't dominate just by putting a chunk first.
"""

import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

RRF_K = 60


@dataclass(frozen=True)
class FusedHit:
    chunk_id: uuid.UUID
    score: float
    ranks: Mapping[str, int]  # list name -> 1-based rank in that list (absent if not in it)


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[uuid.UUID]], *, k: int = RRF_K, top_n: int | None = None
) -> list[FusedHit]:
    """Fuse ranked lists of chunk IDs (best first) into one list, best first."""
    ranks: dict[uuid.UUID, dict[str, int]] = {}
    for name, chunk_ids in ranked_lists.items():
        for rank, chunk_id in enumerate(chunk_ids, start=1):
            # setdefault keeps the first (best) rank if a list repeats a chunk: dedup.
            ranks.setdefault(chunk_id, {}).setdefault(name, rank)

    fused = [
        # fsum is exactly rounded, so equal rank sets give bit-identical scores in any order.
        FusedHit(chunk_id, math.fsum(1 / (k + r) for r in per_list.values()), per_list)
        for chunk_id, per_list in ranks.items()
    ]
    # Highest score first; equal scores are ordered by chunk ID, so ties are deterministic.
    fused.sort(key=lambda hit: (-hit.score, hit.chunk_id))
    return fused if top_n is None else fused[:top_n]
