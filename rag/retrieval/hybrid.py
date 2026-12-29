"""Hybrid retrieval: dense and BM25 candidates, fused, reranked, expanded."""

from __future__ import annotations

from typing import List, Optional, Sequence

from ..logging_setup import get_logger
from ..schema import Chunk, ScoredChunk
from ..stores.base import Retriever
from .fusion import DEFAULT_K, reciprocal_rank_fusion
from .neighbours import expand_with_neighbours
from .rerank import Reranker

log = get_logger(__name__)


def calibrated_score(result: ScoredChunk) -> Optional[float]:
    """The score the relevance threshold is compared against.

    The dense cosine, not the rerank probability. Gating and ordering are
    different jobs: cosine answers "is this passage about the right subject",
    on a scale that means the same thing for every query, while the
    cross-encoder answers "which of these is the better answer" and its
    absolute values swing with the query. Measured on the question set,
    thresholding the rerank score discarded whole result sets whose top chunk
    was correct. RRF scores are rank based and have no absolute meaning, so
    they are never used.
    """
    for key in ("dense", "rerank"):
        if key in result.components:
            return result.components[key]
    return None


class HybridRetriever:
    def __init__(
        self,
        dense: Retriever,
        chunks: Sequence[Chunk],
        bm25: Optional[Retriever] = None,
        reranker: Optional[Reranker] = None,
        candidates: int = 20,
        rrf_k: int = DEFAULT_K,
        neighbour_window: int = 1,
    ):
        self.dense = dense
        self.chunks = list(chunks)
        self.reranker = reranker
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.neighbour_window = neighbour_window

        if bm25 is None:
            from .bm25 import BM25Retriever

            bm25 = BM25Retriever(self.chunks)
        self.bm25 = bm25

    def search(self, query: str, top_k: int = 5, min_score: Optional[float] = None) -> List[ScoredChunk]:
        dense_results = self.dense.search(query, top_k=self.candidates)
        bm25_results = self.bm25.search(query, top_k=self.candidates)
        log.info("Candidates: %d dense, %d bm25", len(dense_results), len(bm25_results))

        fused = reciprocal_rank_fusion([dense_results, bm25_results], k=self.rrf_k)

        if self.reranker is not None:
            fused = self.reranker.rerank(query, fused, top_n=max(top_k, 1))
        else:
            fused = fused[:top_k]

        if min_score is not None:
            # A candidate found only by BM25 has no calibrated score. It matched
            # exact query terms, so it is kept rather than silently dropped.
            kept = [r for r in fused if (calibrated_score(r) or 0.0) >= min_score or calibrated_score(r) is None]
            if not any((calibrated_score(r) or 0.0) >= min_score for r in kept):
                return []
            fused = kept

        return expand_with_neighbours(fused[:top_k], self.chunks, self.neighbour_window)
