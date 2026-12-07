import pytest

from rag.stores.faiss_store import FaissVectorStore, StoreMismatch


def test_build_search_and_round_trip(tmp_path, embedder, chunks):
    store = FaissVectorStore(tmp_path / "store", embedder)
    store.build(chunks)
    store.save()

    reloaded = FaissVectorStore(tmp_path / "store", embedder)
    assert reloaded.exists_on_disk()
    reloaded.load()
    assert [c.chunk_id for c in reloaded.chunks] == [c.chunk_id for c in chunks]
    assert reloaded.chunks[0].metadata["page"] == 0


def test_search_returns_metadata_and_scores(tmp_path, embedder, chunks):
    store = FaissVectorStore(tmp_path / "store", embedder)
    store.build(chunks)
    results = store.search("machine learning is a field of study", top_k=3)
    assert results[0].chunk.source == "notes.txt"
    assert results[0].score == pytest.approx(1.0, abs=1e-5)
    assert results[0].components["dense"] == pytest.approx(results[0].score)


def test_min_score_filters_weak_matches(tmp_path, embedder, chunks):
    store = FaissVectorStore(tmp_path / "store", embedder)
    store.build(chunks)
    assert store.search("completely unrelated xyzzy", top_k=3, min_score=0.99) == []


def test_load_rejects_a_different_embedding_model(tmp_path, embedder, chunks):
    store = FaissVectorStore(tmp_path / "store", embedder)
    store.build(chunks)
    store.save()

    class OtherEmbedder(type(embedder)):
        name = "another-model"

    with pytest.raises(StoreMismatch):
        FaissVectorStore(tmp_path / "store", OtherEmbedder()).load()


def test_build_rejects_empty_input(tmp_path, embedder):
    with pytest.raises(ValueError):
        FaissVectorStore(tmp_path / "store", embedder).build([])
