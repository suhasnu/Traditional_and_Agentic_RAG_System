"""Retrieval metrics.

All of them take the ranked chunks a retriever returned and the labelled
relevant passages, and none of them need an LLM, so a retrieval run costs
nothing but local compute.
"""

from __future__ import annotations

import math
from typing import List, Sequence

from ..schema import ScoredChunk
from .dataset import Relevant


def relevance_flags(results: Sequence[ScoredChunk], relevant: Sequence[Relevant], page_tolerance: int = 1) -> List[int]:
    return [
        1 if any(item.matches(r.chunk, page_tolerance) for item in relevant) else 0
        for r in results
    ]


def hit_rate(flags: Sequence[int]) -> float:
    """1 if any relevant passage was retrieved at all."""
    return 1.0 if any(flags) else 0.0


def precision(flags: Sequence[int]) -> float:
    return sum(flags) / len(flags) if flags else 0.0


def recall(results: Sequence[ScoredChunk], relevant: Sequence[Relevant], page_tolerance: int = 1) -> float:
    """Share of the labelled passages that were found.

    Counted over labels rather than results, so one label matched by two
    neighbouring chunks still counts once.
    """
    if not relevant:
        return 0.0
    found = sum(
        1 for item in relevant if any(item.matches(r.chunk, page_tolerance) for r in results)
    )
    return found / len(relevant)


def reciprocal_rank(flags: Sequence[int]) -> float:
    for position, flag in enumerate(flags, start=1):
        if flag:
            return 1.0 / position
    return 0.0


def ndcg(flags: Sequence[int], total_relevant: int) -> float:
    if not flags or total_relevant <= 0:
        return 0.0
    gain = sum(flag / math.log2(position + 1) for position, flag in enumerate(flags, start=1))
    # Several retrieved chunks can match one label, neighbouring chunks of the
    # same page for instance, so the ideal ranking holds at least as many
    # relevant results as were actually found.
    ideal_count = min(len(flags), max(sum(flags), total_relevant))
    ideal = sum(1 / math.log2(position + 1) for position in range(1, ideal_count + 1))
    return gain / ideal if ideal else 0.0


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
