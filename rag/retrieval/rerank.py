"""Cross-encoder reranking.

The retrievers score a query and a chunk separately, which is fast but blind to
how they relate. A cross-encoder reads both together and is far more accurate,
so it is used to reorder a small candidate set rather than search the corpus.
"""

from __future__ import annotations

import math
from typing import List, Optional, Protocol, Sequence, runtime_checkable

from ..logging_setup import get_logger
from ..schema import ScoredChunk

log = get_logger(__name__)


@runtime_checkable
class Reranker(Protocol):
    def rerank(self, query: str, results: Sequence[ScoredChunk], top_n: Optional[int] = None) -> List[ScoredChunk]: ...


def _sigmoid(value: float) -> float:
    # The model emits an unbounded logit; a probability keeps the score on the
    # same [0, 1] scale as the cosine similarities, so one threshold works.
    return 1.0 / (1.0 + math.exp(-value))


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self.model = CrossEncoder(model_name)
        log.info("Loaded reranker %s", model_name)

    def rerank(self, query: str, results: Sequence[ScoredChunk], top_n: Optional[int] = None) -> List[ScoredChunk]:
        if not results:
            return []

        logits = self.model.predict([(query, r.chunk.text) for r in results])
        for result, logit in zip(results, logits):
            probability = _sigmoid(float(logit))
            result.components["rerank"] = probability
            result.score = probability

        ordered = sorted(results, key=lambda r: r.score, reverse=True)
        return ordered[:top_n] if top_n else ordered
