"""Assemble the retriever described by the configuration."""

from __future__ import annotations

from ..config import Config
from ..logging_setup import get_logger
from ..stores.base import Retriever, VectorStore

log = get_logger(__name__)


def build_retriever(config: Config, store: VectorStore) -> Retriever:
    mode = config.retrieval.mode.lower()
    if mode == "dense":
        return store
    if mode != "hybrid":
        raise ValueError(f"Unknown retrieval mode: {mode}. Use dense or hybrid.")

    from .hybrid import HybridRetriever

    reranker = None
    if config.rerank.enabled:
        from .rerank import CrossEncoderReranker

        reranker = CrossEncoderReranker(config.rerank.model)

    return HybridRetriever(
        dense=store,
        chunks=store.all_chunks(),
        reranker=reranker,
        candidates=config.retrieval.candidates,
        rrf_k=config.retrieval.rrf_k,
        neighbour_window=config.retrieval.neighbour_window,
    )
