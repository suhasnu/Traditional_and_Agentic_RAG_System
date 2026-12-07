from rag.pipelines.traditional import TraditionalRAG, confidence_from_scores, format_context
from rag.schema import ScoredChunk
from rag.stores.faiss_store import FaissVectorStore


def _pipeline(tmp_path, embedder, llm, chunks, min_score=0.0):
    store = FaissVectorStore(tmp_path / "store", embedder)
    store.build(chunks)
    return TraditionalRAG(store, llm, top_k=2, min_score=min_score)


def test_answer_carries_sources_and_confidence(tmp_path, embedder, llm, chunks):
    rag = _pipeline(tmp_path, embedder, llm, chunks)
    answer = rag.ask("machine learning is a field of study")

    assert answer.answer == "generated answer"
    assert "notes.txt" in answer.sources[0]
    assert answer.confidence > 0
    assert len(rag.history) == 1


def test_context_is_numbered_for_citations(tmp_path, embedder, llm, chunks):
    rag = _pipeline(tmp_path, embedder, llm, chunks)
    rag.ask("transformer attention")
    prompt = llm.prompts[0]
    assert "[1]" in prompt and "page 1" in prompt


def test_refuses_to_answer_without_relevant_context(tmp_path, embedder, llm, chunks):
    rag = _pipeline(tmp_path, embedder, llm, chunks, min_score=0.99)
    answer = rag.ask("something unrelated entirely")

    assert answer.confidence == 0.0
    assert answer.sources == []
    assert llm.prompts == []


def test_confidence_is_zero_without_results():
    assert confidence_from_scores([]) == 0.0


def test_format_context_numbers_every_block(chunks):
    text = format_context([ScoredChunk(chunks[0], 0.9), ScoredChunk(chunks[1], 0.5)])
    assert text.count("[") >= 2
