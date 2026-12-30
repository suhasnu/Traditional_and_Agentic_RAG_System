"""The tools the agent can call against the document collection.

Each returns text, because that is what goes back into the conversation, and
records the chunks it touched so the pipeline can still report citations. The
schemas are what the provider validates arguments against.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from pydantic import BaseModel, Field

from ..logging_setup import get_logger
from ..schema import Chunk, ScoredChunk

log = get_logger(__name__)

NOTHING_FOUND = "No passage in the collection matched that query."


class SearchDocumentsArgs(BaseModel):
    query: str = Field(description="What to search for. Use the words a document would use.")
    top_k: int = Field(default=5, ge=1, le=10, description="How many passages to return.")


class ReadPageArgs(BaseModel):
    source: str = Field(description="A source path exactly as list_sources returns it.")
    page: Optional[int] = Field(default=None, description="Zero based page number. Omit for files without pages.")


class ListSourcesArgs(BaseModel):
    pass


class DocumentTools:
    def __init__(self, retriever: Any, chunks: Sequence[Chunk], min_score: Optional[float] = None):
        self.retriever = retriever
        self.chunks = list(chunks)
        self.min_score = min_score
        # Passages the agent has seen this run, numbered continuously. A second
        # search must not restart at [1], or a citation of [2] is ambiguous.
        self.passages: Dict[int, ScoredChunk] = {}

    @property
    def retrieved(self) -> List[ScoredChunk]:
        return [self.passages[n] for n in sorted(self.passages)]

    def reset(self) -> None:
        self.passages = {}

    def _number(self, result: ScoredChunk) -> int:
        """The number this passage is cited by, reusing it if already seen."""
        for number, seen in self.passages.items():
            if seen.chunk.chunk_id == result.chunk.chunk_id:
                return number
        number = len(self.passages) + 1
        self.passages[number] = result
        return number

    def search_documents(self, query: str, top_k: int = 5) -> str:
        results = self.retriever.search(query, top_k=top_k, min_score=self.min_score)
        log.info("tool search_documents(%r, top_k=%d) -> %d passages", query, top_k, len(results))
        if not results:
            return NOTHING_FOUND

        blocks = [
            f"[{self._number(result)}] {result.chunk.citation()}\n{result.chunk.text}"
            for result in results
        ]
        return "\n\n".join(blocks)

    def list_sources(self) -> str:
        sources: List[str] = []
        for chunk in self.chunks:
            if chunk.source not in sources:
                sources.append(chunk.source)
        log.info("tool list_sources() -> %d sources", len(sources))
        return "\n".join(f"- {name}" for name in sources)

    def read_page(self, source: str, page: Optional[int] = None) -> str:
        matching = [
            c for c in self.chunks
            if c.source == source and (page is None or c.page == page)
        ]
        log.info("tool read_page(%r, page=%s) -> %d chunks", source, page, len(matching))
        if not matching:
            return f"Nothing indexed for {source}" + (f" page {page}" if page is not None else "")

        matching.sort(key=lambda c: c.metadata.get("chunk_index", 0))
        numbers = [self._number(ScoredChunk(chunk=c, score=0.0, components={})) for c in matching]
        body = "\n".join(c.text for c in matching)
        return f"[{numbers[0]}] {matching[0].citation()}\n{body}"

    def specs(self) -> List[Dict[str, Any]]:
        """Name, description and argument schema for each tool, for binding."""
        return [
            {
                "name": "search_documents",
                "description": (
                    "Search the collection for passages relevant to a query. Returns numbered "
                    "passages with their source and page. Use this first for most questions, "
                    "and again with different wording if the first results are not useful."
                ),
                "args_schema": SearchDocumentsArgs,
                "fn": self.search_documents,
            },
            {
                "name": "list_sources",
                "description": (
                    "List every document in the collection. Use this to find out what the "
                    "collection covers before searching, or to check whether a particular "
                    "document is present."
                ),
                "args_schema": ListSourcesArgs,
                "fn": self.list_sources,
            },
            {
                "name": "read_page",
                "description": (
                    "Read the full text of one page of one document. Use this after a search "
                    "when a passage is cut off and the surrounding text would settle the answer."
                ),
                "args_schema": ReadPageArgs,
                "fn": self.read_page,
            },
        ]
