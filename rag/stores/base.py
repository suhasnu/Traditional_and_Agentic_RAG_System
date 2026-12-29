"""The interface every store and retriever in the project satisfies.

Keeping the stores behind one protocol is what lets the pipelines and the
evaluation runner treat FAISS and Chroma as a configuration choice.
"""

from __future__ import annotations

from typing import List, Optional, Protocol, Sequence, runtime_checkable

from ..schema import Chunk, ScoredChunk


@runtime_checkable
class Retriever(Protocol):
    def search(self, query: str, top_k: int = 5, min_score: Optional[float] = None) -> List[ScoredChunk]: ...


@runtime_checkable
class VectorStore(Retriever, Protocol):
    def build(self, chunks: Sequence[Chunk]) -> None: ...

    def all_chunks(self) -> List[Chunk]:
        """Every indexed chunk, needed to build the BM25 index over the same corpus."""
        ...

    def save(self) -> None: ...

    def load(self) -> None: ...

    def exists_on_disk(self) -> bool: ...
