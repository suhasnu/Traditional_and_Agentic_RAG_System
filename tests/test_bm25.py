from rag.retrieval.bm25 import BM25Retriever, tokenize


def test_tokenize_lowercases_and_drops_punctuation():
    assert tokenize("Attention, is all you need!") == ["attention", "is", "all", "you", "need"]


def test_finds_exact_terms(chunks):
    results = BM25Retriever(chunks).search("transformer", top_k=3)
    assert results[0].chunk.source == "doc.pdf"
    assert results[0].components["bm25"] > 0


def test_chunks_with_no_matching_term_are_excluded(chunks):
    assert BM25Retriever(chunks).search("xylophone quantum", top_k=3) == []


def test_empty_corpus_is_rejected():
    import pytest

    with pytest.raises(ValueError):
        BM25Retriever([])
