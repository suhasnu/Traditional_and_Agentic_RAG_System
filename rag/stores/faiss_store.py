"""FAISS index plus chunk metadata, persisted to disk.

Vectors are unit length and the index is inner product, so a score is a cosine
similarity in [-1, 1] and the retrieval threshold means the same thing whatever
the embedding model.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from ..embeddings import Embedder
from ..logging_setup import get_logger
from ..schema import Chunk, ScoredChunk

log = get_logger(__name__)

INDEX_FILE = "faiss.index"
CHUNKS_FILE = "chunks.json"
MANIFEST_FILE = "manifest.json"


class StoreMismatch(RuntimeError):
    """The index on disk was built with different settings than the ones asked for."""


class FaissVectorStore:
    def __init__(self, persist_dir: str | Path, embedder: Embedder):
        self.persist_dir = Path(persist_dir)
        self.embedder = embedder
        self.index = None
        self.chunks: List[Chunk] = []

    @property
    def is_built(self) -> bool:
        return self.index is not None and len(self.chunks) > 0

    def exists_on_disk(self) -> bool:
        return (self.persist_dir / INDEX_FILE).exists() and (self.persist_dir / CHUNKS_FILE).exists()

    def all_chunks(self) -> List[Chunk]:
        return list(self.chunks)

    def build(self, chunks: Sequence[Chunk]) -> None:
        import faiss

        if not chunks:
            raise ValueError("No chunks to index")

        vectors = self.embedder.encode_documents([c.text for c in chunks])
        if vectors.shape[1] != self.embedder.dimension:
            raise StoreMismatch(f"Embedder returned {vectors.shape[1]} dims, expected {self.embedder.dimension}")

        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.chunks = list(chunks)
        log.info("Indexed %d chunks (%d dims)", len(self.chunks), vectors.shape[1])

    def save(self) -> None:
        import faiss

        if not self.is_built:
            raise RuntimeError("Nothing to save, build the store first")

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.persist_dir / INDEX_FILE))
        (self.persist_dir / CHUNKS_FILE).write_text(
            json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        (self.persist_dir / MANIFEST_FILE).write_text(
            json.dumps(
                {
                    "embedding_model": self.embedder.name,
                    "dimension": self.embedder.dimension,
                    "metric": "cosine",
                    "chunks": len(self.chunks),
                },
                indent=1,
            ),
            encoding="utf-8",
        )
        log.info("Saved store to %s", self.persist_dir)

    def load(self) -> None:
        import faiss

        manifest_path = self.persist_dir / MANIFEST_FILE
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("embedding_model") != self.embedder.name:
                raise StoreMismatch(
                    f"Store was built with {manifest.get('embedding_model')} but "
                    f"{self.embedder.name} is configured. Delete {self.persist_dir} and rebuild."
                )

        self.index = faiss.read_index(str(self.persist_dir / INDEX_FILE))
        raw = json.loads((self.persist_dir / CHUNKS_FILE).read_text(encoding="utf-8"))
        self.chunks = [Chunk(**item) for item in raw]
        log.info("Loaded %d chunks from %s", len(self.chunks), self.persist_dir)

    def search(self, query: str, top_k: int = 5, min_score: Optional[float] = None) -> List[ScoredChunk]:
        if not self.is_built:
            raise RuntimeError("Store is empty, build or load it first")

        query_vector = np.asarray([self.embedder.encode_query(query)], dtype="float32")
        scores, indices = self.index.search(query_vector, min(top_k, len(self.chunks)))

        results: List[ScoredChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            if min_score is not None and float(score) < min_score:
                continue
            results.append(ScoredChunk(chunk=self.chunks[idx], score=float(score), components={"dense": float(score)}))
        return results
