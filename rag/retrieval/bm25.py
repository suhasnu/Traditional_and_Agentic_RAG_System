"""BM25 keyword retrieval over the same chunks the vector store holds.

Dense search misses exact terms: an unusual token, an identifier, a number.
BM25 finds those and misses paraphrases, which is why the two are combined.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence

from ..logging_setup import get_logger
from ..schema import Chunk, ScoredChunk

log = get_logger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return _TOKEN.findall(text.lower())


class BM25Retriever:
    def __init__(self, chunks: Sequence[Chunk]):
        from rank_bm25 import BM25Okapi

        if not chunks:
            raise ValueError("BM25 needs at least one chunk")
        self.chunks = list(chunks)
        self.index = BM25Okapi([tokenize(c.text) for c in self.chunks])
        log.info("BM25 index over %d chunks", len(self.chunks))

    def search(self, query: str, top_k: int = 5, min_score: Optional[float] = None) -> List[ScoredChunk]:
        scores = self.index.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results: List[ScoredChunk] = []
        for idx in ranked:
            score = float(scores[idx])
            # A zero score means no query term occurs in the chunk.
            if score <= 0.0:
                continue
            results.append(ScoredChunk(chunk=self.chunks[idx], score=score, components={"bm25": score}))
        return results
