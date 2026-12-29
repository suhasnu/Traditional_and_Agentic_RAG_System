"""ChromaDB store: a persistent collection with the same interface as FAISS.

Chroma returns an L2 distance on normalised vectors, which is converted back to
a cosine similarity so the retrieval threshold means the same thing here.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

from ..embeddings import Embedder
from ..logging_setup import get_logger
from ..schema import Chunk, ScoredChunk

log = get_logger(__name__)


def _distance_to_cosine(distance: float) -> float:
    # For unit vectors, squared L2 distance = 2 - 2 * cosine.
    return 1.0 - (float(distance) / 2.0)


class ChromaVectorStore:
    def __init__(
        self,
        persist_dir: str | Path,
        embedder: Embedder,
        collection_name: str = "documents",
    ):
        import chromadb

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "l2", "embedding_model": embedder.name},
        )
        log.info("Chroma collection '%s' holds %d documents", collection_name, self.collection.count())

    def exists_on_disk(self) -> bool:
        return self.collection.count() > 0

    def all_chunks(self) -> List[Chunk]:
        response = self.collection.get(include=["documents", "metadatas"])
        return [
            Chunk(chunk_id=chunk_id, text=text or "", metadata=dict(metadata or {}))
            for chunk_id, text, metadata in zip(
                response.get("ids") or [],
                response.get("documents") or [],
                response.get("metadatas") or [],
            )
        ]

    def build(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            raise ValueError("No chunks to index")

        vectors = self.embedder.encode_documents([c.text for c in chunks])
        # Chroma only accepts scalar metadata values.
        metadatas = [
            {k: v for k, v in c.metadata.items() if isinstance(v, (str, int, float, bool))}
            for c in chunks
        ]
        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=[v.tolist() for v in vectors],
            metadatas=metadatas,
        )
        log.info("Added %d chunks to Chroma", len(chunks))

    def save(self) -> None:
        """Chroma's PersistentClient writes on add, so there is nothing to flush."""

    def load(self) -> None:
        log.info("Chroma collection '%s' ready (%d documents)", self.collection_name, self.collection.count())

    def search(self, query: str, top_k: int = 5, min_score: Optional[float] = None) -> List[ScoredChunk]:
        query_vector = self.embedder.encode_query(query)
        response = self.collection.query(query_embeddings=[query_vector.tolist()], n_results=top_k)

        documents = (response.get("documents") or [[]])[0]
        metadatas = (response.get("metadatas") or [[]])[0]
        distances = (response.get("distances") or [[]])[0]
        ids = (response.get("ids") or [[]])[0]

        results: List[ScoredChunk] = []
        for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
            score = _distance_to_cosine(distance)
            if min_score is not None and score < min_score:
                continue
            chunk = Chunk(chunk_id=chunk_id, text=text, metadata=dict(metadata or {}))
            results.append(ScoredChunk(chunk=chunk, score=score, components={"dense": score}))
        return results
