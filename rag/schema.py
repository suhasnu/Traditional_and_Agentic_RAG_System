"""Data structures passed between the stages of the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Chunk:
    """One embeddable unit of text together with where it came from."""

    chunk_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def source(self) -> str:
        return str(self.metadata.get("source", "unknown"))

    @property
    def page(self) -> int | None:
        page = self.metadata.get("page")
        return int(page) if page is not None else None

    def citation(self) -> str:
        page = self.page
        return f"{self.source}, page {page + 1}" if page is not None else self.source


@dataclass
class ScoredChunk:
    """A chunk returned by a retriever, with the score that retriever gave it."""

    chunk: Chunk
    score: float
    # Per retriever scores and ranks, filled in by the hybrid retriever so the
    # contribution of each component stays inspectable.
    components: Dict[str, float] = field(default_factory=dict)


@dataclass
class Answer:
    question: str
    answer: str
    sources: List[str]
    confidence: float
    retrieved: List[ScoredChunk] = field(default_factory=list)
    # What the agent decided on the way to this answer, for inspection.
    trace: List[str] = field(default_factory=list)

    def __str__(self) -> str:
        lines = [self.answer, "", f"Confidence: {self.confidence:.2f}"]
        if self.sources:
            lines.append("Sources: " + "; ".join(self.sources))
        return "\n".join(lines)
