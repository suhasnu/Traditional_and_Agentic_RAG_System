from tests.conftest import BrokenStructuredLLM, FakeStructuredLLM

from rag.pipelines.agentic import AgenticRAG
from rag.pipelines.schemas import RelevanceGrades, RouteDecision
from rag.stores.faiss_store import FaissVectorStore


def _agent(tmp_path, embedder, llm, chunks, **kwargs):
    store = FaissVectorStore(tmp_path / "store", embedder)
    store.build(chunks)
    kwargs.setdefault("top_k", 3)
    kwargs.setdefault("min_score", 0.0)
    kwargs.setdefault("min_relevant", 1)
    return AgenticRAG(store, llm, fast_llm=llm, **kwargs)


def test_every_decision_goes_through_a_schema(tmp_path, embedder, chunks):
    llm = FakeStructuredLLM(route="retrieve", relevant=[1])
    answer = _agent(tmp_path, embedder, llm, chunks).ask("what is machine learning")

    assert llm.structured_calls == ["RouteDecision", "RelevanceGrades", "GroundednessCheck"]
    # Only the answer itself is free text.
    assert llm.text_calls == 1
    assert answer.sources


def test_the_grader_keeps_exactly_the_passages_the_schema_names(tmp_path, embedder, chunks):
    llm = FakeStructuredLLM(relevant=[2])
    answer = _agent(tmp_path, embedder, llm, chunks).ask("what is machine learning")

    assert len(answer.retrieved) == 1


def test_an_empty_grade_triggers_the_rewrite(tmp_path, embedder, chunks):
    llm = FakeStructuredLLM(relevant=[])
    agent = _agent(tmp_path, embedder, llm, chunks, min_relevant=1, max_attempts=2)
    answer = agent.ask("what is machine learning")

    assert "RewrittenQuery" in llm.structured_calls
    assert "No passage" in answer.answer


def test_a_failed_structured_call_falls_back_to_parsing_text(tmp_path, embedder, chunks):
    llm = BrokenStructuredLLM(grade="1")
    answer = _agent(tmp_path, embedder, llm, chunks).ask("what is machine learning")

    # The agent still works, using the pre-schema text path.
    assert answer.sources
    assert llm.calls["route"] == 1
    assert llm.calls["grade"] == 1


def test_a_provider_without_schema_support_still_works(tmp_path, embedder, llm, chunks):
    from tests.conftest import FakeAgentLLM

    plain = FakeAgentLLM(grade="1")
    assert not hasattr(plain, "with_structured_output")
    answer = _agent(tmp_path, embedder, plain, chunks).ask("what is machine learning")
    assert answer.sources


def test_route_schema_rejects_an_invalid_value():
    import pytest
    from pydantic import ValidationError

    RouteDecision(route="decline")
    with pytest.raises(ValidationError):
        RouteDecision(route="guess")


def test_grades_default_to_nothing_relevant():
    assert RelevanceGrades().relevant == []
