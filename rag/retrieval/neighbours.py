"""Stitch adjacent chunks back onto a retrieved chunk.

Chunking cuts text at a fixed length, so a definition or a sentence can end up
split across two chunks and the retrieved half reads as truncated. Pulling the
neighbours of a hit back in restores the surrounding sentences without changing
what was ranked or what gets cited.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from ..schema import Chunk, ScoredChunk


def index_by_position(chunks: Sequence[Chunk]) -> Dict[tuple, Chunk]:
    return {(c.source, c.metadata.get("chunk_index")): c for c in chunks}


def expand_with_neighbours(
    results: Sequence[ScoredChunk],
    chunks: Sequence[Chunk],
    window: int = 1,
) -> List[ScoredChunk]:
    if window <= 0:
        return list(results)

    positions = index_by_position(chunks)
    expanded: List[ScoredChunk] = []

    for result in results:
        chunk = result.chunk
        index = chunk.metadata.get("chunk_index")
        if index is None:
            expanded.append(result)
            continue

        parts: List[str] = []
        for offset in range(-window, window + 1):
            neighbour = chunk if offset == 0 else positions.get((chunk.source, index + offset))
            if neighbour is not None:
                parts.append(neighbour.text)

        if len(parts) == 1:
            expanded.append(result)
            continue

        # The citation stays that of the retrieved chunk, the neighbours only
        # widen the context handed to the model.
        widened = Chunk(chunk_id=chunk.chunk_id, text=" ".join(parts), metadata=dict(chunk.metadata))
        widened.metadata["expanded_window"] = window
        expanded.append(ScoredChunk(chunk=widened, score=result.score, components=dict(result.components)))

    return expanded
