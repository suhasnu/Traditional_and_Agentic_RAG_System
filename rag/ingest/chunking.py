"""Split documents into chunks, keeping their source metadata intact."""

from __future__ import annotations

from typing import Any, List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..logging_setup import get_logger
from ..schema import Chunk
from ..text_clean import clean_text

log = get_logger(__name__)


def chunk_documents(documents: List[Any], chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    split = splitter.split_documents(documents)

    chunks: List[Chunk] = []
    per_source: dict[str, int] = {}

    for doc in split:
        text = clean_text(doc.page_content)
        if not text:
            continue
        source = doc.metadata.get("source", "unknown")
        index = per_source.get(source, 0)
        per_source[source] = index + 1
        metadata = dict(doc.metadata)
        metadata["chunk_index"] = index
        chunks.append(Chunk(chunk_id=f"{source}#{index}", text=text, metadata=metadata))

    log.info("Split %d documents into %d chunks", len(documents), len(chunks))
    return chunks
