import pytest

from rag.config import load_config
from rag.retrieval.factory import build_retriever
from rag.retrieval.hybrid import HybridRetriever, calibrated_score
from rag.schema import ScoredChunk
from rag.stores.base import Retriever
from rag.stores.faiss_store import FaissVectorStore


def _store(tmp_path, embedder, chunks):
    store = FaissVectorStore(tmp_path / "store", embedder)
    store.build(chunks)
    return store


def test_hybrid_satisfies_the_retriever_protocol(tmp_path, embedder, split_chunks):
    store = _store(tmp_path, embedder, split_chunks)
    assert isinstance(HybridRetriever(store, split_chunks), Retriever)


def test_keyword_only_match_is_found_when_dense_misses(tmp_path, embedder, split_chunks):
    store = _store(tmp_path, embedder, split_chunks)
    hybrid = HybridRetriever(store, split_chunks, candidates=10, neighbour_window=0)

    results = hybrid.search("gardening", top_k=3)
    assert any(r.chunk.source == "other.txt" for r in results)


def test_reranker_reorders_the_fused_candidates(tmp_path, embedder, split_chunks, reranker):
    store = _store(tmp_path, embedder, split_chunks)
    hybrid = HybridRetriever(store, split_chunks, reranker=reranker, candidates=10, neighbour_window=0)

    results = hybrid.search("the output is computed as a weighted sum", top_k=2)
    assert results[0].chunk.chunk_id == "paper.pdf#1"
    assert "rerank" in results[0].components


def test_results_are_expanded_with_neighbours(tmp_path, embedder, split_chunks, reranker):
    store = _store(tmp_path, embedder, split_chunks)
    hybrid = HybridRetriever(store, split_chunks, reranker=reranker, candidates=10, neighbour_window=1)

    results = hybrid.search("an attention function maps a query", top_k=1)
    assert "weighted sum" in results[0].chunk.text


def test_nothing_relevant_returns_empty(tmp_path, embedder, split_chunks, reranker):
    store = _store(tmp_path, embedder, split_chunks)
    hybrid = HybridRetriever(store, split_chunks, reranker=reranker, candidates=10, neighbour_window=0)

    assert hybrid.search("entirely unrelated subject matter", top_k=3, min_score=0.99) == []


def test_calibrated_score_prefers_the_cosine(chunks):
    both = ScoredChunk(chunks[0], 0.5, {"dense": 0.4, "rerank": 0.8, "rrf": 0.01})
    dense_only = ScoredChunk(chunks[0], 0.4, {"dense": 0.4, "rrf": 0.01})
    rerank_only = ScoredChunk(chunks[0], 0.8, {"rerank": 0.8, "rrf": 0.01})
    bm25_only = ScoredChunk(chunks[0], 0.01, {"bm25": 3.0, "rrf": 0.01})

    assert calibrated_score(both) == 0.4
    assert calibrated_score(dense_only) == 0.4
    assert calibrated_score(rerank_only) == 0.8
    assert calibrated_score(bm25_only) is None


def test_factory_builds_dense_mode_as_the_store_itself(tmp_path, embedder, split_chunks):
    store = _store(tmp_path, embedder, split_chunks)
    config = load_config()
    config.retrieval.mode = "dense"
    assert build_retriever(config, store) is store


def test_factory_rejects_an_unknown_mode(tmp_path, embedder, split_chunks):
    store = _store(tmp_path, embedder, split_chunks)
    config = load_config()
    config.retrieval.mode = "magic"
    with pytest.raises(ValueError, match="Unknown retrieval mode"):
        build_retriever(config, store)


def test_factory_builds_hybrid_without_a_reranker_when_disabled(tmp_path, embedder, split_chunks):
    store = _store(tmp_path, embedder, split_chunks)
    config = load_config()
    config.retrieval.mode = "hybrid"
    config.rerank.enabled = False

    retriever = build_retriever(config, store)
    assert isinstance(retriever, HybridRetriever)
    assert retriever.reranker is None


def test_the_threshold_uses_the_cosine_not_the_rerank_score(chunks):
    # A chunk the cross-encoder scored low but that is clearly on topic by
    # cosine must survive the gate, otherwise one bad rerank discards the set.
    result = ScoredChunk(chunks[0], 0.02, {"dense": 0.62, "rerank": 0.02, "rrf": 0.01})
    assert calibrated_score(result) == 0.62
