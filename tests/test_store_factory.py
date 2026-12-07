import pytest

from rag.config import load_config
from rag.stores.base import Retriever, VectorStore
from rag.stores.factory import build_store
from rag.stores.faiss_store import FaissVectorStore


def test_faiss_is_the_default_backend(embedder):
    store = build_store(load_config(), embedder)
    assert isinstance(store, FaissVectorStore)


def test_unknown_backend_is_rejected(embedder):
    config = load_config()
    config.store.backend = "pinecone"
    with pytest.raises(ValueError, match="Unknown store backend"):
        build_store(config, embedder)


def test_faiss_store_satisfies_the_protocols(tmp_path, embedder):
    store = FaissVectorStore(tmp_path, embedder)
    assert isinstance(store, Retriever)
    assert isinstance(store, VectorStore)
