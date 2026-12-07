from rag.pipelines.agentic import AgenticRAG
from rag.stores.faiss_store import FaissVectorStore


def _agent(tmp_path, embedder, llm, chunks, min_score=0.0):
    store = FaissVectorStore(tmp_path / "store", embedder)
    store.build(chunks)
    return AgenticRAG(store, llm, top_k=2, min_score=min_score)


def test_question_that_needs_context_is_grounded(tmp_path, embedder, llm, chunks):
    agent = _agent(tmp_path, embedder, llm, chunks)
    answer = agent.ask("What is machine learning is a field of study")

    assert answer.sources
    assert "Context:" in llm.prompts[0]


def test_question_that_needs_no_retrieval_skips_the_store(tmp_path, embedder, llm, chunks):
    agent = _agent(tmp_path, embedder, llm, chunks)
    answer = agent.ask("Translate hello into German")

    assert answer.sources == []
    assert answer.confidence == 0.0
    assert "Context:" not in llm.prompts[0]


def test_routing_decision(tmp_path, embedder, llm, chunks):
    agent = _agent(tmp_path, embedder, llm, chunks)
    assert agent._route({"needs_retrieval": True}) == "retrieve"
    assert agent._route({"needs_retrieval": False}) == "generate"
