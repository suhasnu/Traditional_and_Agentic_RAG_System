"""Reciprocal rank fusion.

BM25 scores and cosine similarities are on different scales, so they cannot be
added. RRF ignores the scores and uses only the ranks, which makes it robust
without any per-corpus weight tuning.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from ..schema import ScoredChunk

DEFAULT_K = 60


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[ScoredChunk]],
    k: int = DEFAULT_K,
    top_k: int | None = None,
) -> List[ScoredChunk]:
    fused: Dict[str, ScoredChunk] = {}
    scores: Dict[str, float] = {}

    for results in result_lists:
        for rank, result in enumerate(results, start=1):
            chunk_id = result.chunk.chunk_id
            # The constant k dampens the influence of the very top ranks, so one
            # retriever being confident cannot dominate the other entirely.
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            if chunk_id not in fused:
                fused[chunk_id] = ScoredChunk(chunk=result.chunk, score=0.0, components={})
            fused[chunk_id].components.update(result.components)

    for chunk_id, result in fused.items():
        result.score = scores[chunk_id]
        result.components["rrf"] = scores[chunk_id]

    ordered = sorted(fused.values(), key=lambda r: r.score, reverse=True)
    return ordered[:top_k] if top_k else ordered
