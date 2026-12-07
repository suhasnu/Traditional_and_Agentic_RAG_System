"""Pick a store from configuration, so the backend is one line in config.yaml."""

from __future__ import annotations

from ..config import Config
from ..embeddings import Embedder
from .base import VectorStore


def build_store(config: Config, embedder: Embedder) -> VectorStore:
    backend = config.store.backend.lower()

    if backend == "faiss":
        from .faiss_store import FaissVectorStore

        return FaissVectorStore(config.persist_dir, embedder)

    if backend == "chroma":
        from .chroma_store import ChromaVectorStore

        return ChromaVectorStore(config.store.chroma_dir, embedder, config.store.collection)

    raise ValueError(f"Unknown store backend: {backend}. Use faiss or chroma.")
