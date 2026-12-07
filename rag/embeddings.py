"""Embedding models behind a small interface the stores and tests share."""

from __future__ import annotations

from typing import List, Protocol, Sequence, runtime_checkable

import numpy as np

from .logging_setup import get_logger

log = get_logger(__name__)


@runtime_checkable
class Embedder(Protocol):
    name: str
    dimension: int

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_query(self, text: str) -> np.ndarray: ...


def _normalize(matrix: np.ndarray) -> np.ndarray:
    """Unit length rows, so an inner product equals cosine similarity."""
    matrix = np.asarray(matrix, dtype="float32")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name)
        # Renamed in newer sentence-transformers releases.
        get_dimension = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dimension = int(get_dimension())
        log.info("Loaded embedding model %s (%d dims)", model_name, self.dimension)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            show_progress_bar=len(texts) > 128,
        )
        return _normalize(vectors)

    def encode_query(self, text: str) -> np.ndarray:
        return _normalize(self.model.encode([text]))[0]


def build_embedder(model_name: str, batch_size: int = 32) -> Embedder:
    return SentenceTransformerEmbedder(model_name, batch_size)
