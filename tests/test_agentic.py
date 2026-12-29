from tests.conftest import FakeAgentLLM

from rag.pipelines.agentic import AgenticRAG, parse_grade
from rag.stores.faiss_store import FaissVectorStore


def _agent(tmp_path, embedder, llm, chunks, **kwargs):
    store = FaissVectorStore(tmp_path / "store", embedder)
    store.build(chunks)
    kwargs.setdefault("top_k", 3)
    kwargs.setdefault("min_score", 0.0)
    kwargs.setdefault("min_relevant", 1)
    return AgenticRAG(store, llm, fast_llm=llm, **kwargs)


def test_direct_route_skips_retrieval(tmp_path, embedder, chunks):
    llm = FakeAgentLLM(route="DIRECT")
    answer = _agent(tmp_path, embedder, llm, chunks).ask("Translate hello into German")

    assert answer.sources == []
    assert answer.confidence == 0.0
    assert llm.calls["grade"] == 0


def test_retrieve_route_grounds_the_answer(tmp_path, embedder, chunks):
    llm = FakeAgentLLM(grade="1")
    answer = _agent(tmp_path, embedder, llm, chunks).ask("what is machine learning is a field of study")

    assert answer.sources
    assert llm.calls["grade"] == 1
    assert llm.calls["check"] == 1


def test_grader_discards_irrelevant_chunks(tmp_path, embedder, chunks):
    llm = FakeAgentLLM(grade="2")
    agent = _agent(tmp_path, embedder, llm, chunks)
    answer = agent.ask("what is machine learning")

    assert len(answer.retrieved) == 1


def test_weak_results_trigger_one_rewrite_and_retry(tmp_path, embedder, chunks):
    # First round grades nothing useful, second round keeps a passage.
    llm = FakeAgentLLM(grade=["NONE", "1"])
    agent = _agent(tmp_path, embedder, llm, chunks, min_relevant=1, max_attempts=2)
    answer = agent.ask("what is machine learning")

    assert llm.calls["rewrite"] == 1
    assert any("Rewrote query" in note for note in answer.trace)
    assert answer.sources


def test_the_retry_loop_is_bounded(tmp_path, embedder, chunks):
    llm = FakeAgentLLM(grade="NONE")
    agent = _agent(tmp_path, embedder, llm, chunks, min_relevant=2, max_attempts=3)
    answer = agent.ask("what is machine learning")

    assert llm.calls["rewrite"] == 2
    assert agent.max_attempts == 3
    assert "No passage" in answer.answer


def test_unsupported_answers_are_flagged(tmp_path, embedder, chunks):
    llm = FakeAgentLLM(grade="1", check="UNSUPPORTED")
    answer = _agent(tmp_path, embedder, llm, chunks).ask("what is machine learning")

    assert "could not be confirmed" in answer.answer


def test_grading_and_checking_can_be_switched_off(tmp_path, embedder, chunks):
    llm = FakeAgentLLM()
    agent = _agent(tmp_path, embedder, llm, chunks, grade_documents=False, check_groundedness=False, llm_routing=False)
    agent.ask("what is machine learning")

    assert llm.calls == {"route": 0, "grade": 0, "rewrite": 0, "check": 0, "answer": 1}


def test_parse_grade_reads_the_kept_numbers():
    assert parse_grade("1,3", 5) == [0, 2]
    assert parse_grade(" 2 , 4 ", 5) == [1, 3]
    assert parse_grade("NONE", 5) == []


def test_parse_grade_keeps_everything_when_the_reply_is_unusable():
    assert parse_grade("I think they all look relevant", 3) == [0, 1, 2]
    assert parse_grade("99", 3) == [0, 1, 2]


def test_corpus_listing_is_given_to_the_router(tmp_path, embedder, chunks):
    from rag.pipelines.agentic import describe_corpus

    llm = FakeAgentLLM(grade="1")
    agent = _agent(tmp_path, embedder, llm, chunks, corpus_description=describe_corpus(chunks))
    agent.ask("what is machine learning")

    route_prompt = next(p for p in llm.prompts if "RETRIEVE, DIRECT or DECLINE" in p)
    assert "doc.pdf" in route_prompt
    assert "notes.txt" in route_prompt


def test_describe_corpus_lists_each_source_once(chunks):
    from rag.pipelines.agentic import describe_corpus

    assert describe_corpus(chunks) == "- doc.pdf\n- notes.txt"


def test_describe_corpus_truncates_a_large_collection():
    from rag.pipelines.agentic import describe_corpus
    from rag.schema import Chunk

    many = [Chunk(f"f{i}#0", "text", {"source": f"file{i}.pdf"}) for i in range(30)]
    description = describe_corpus(many, limit=25)

    assert description.count("\n") == 25
    assert "and 5 more files" in description


def test_decline_route_answers_from_nothing(tmp_path, embedder, chunks):
    llm = FakeAgentLLM(route="DECLINE")
    answer = _agent(tmp_path, embedder, llm, chunks).ask("What is the weather next week?")

    assert "cannot contain" in answer.answer
    assert answer.sources == []
    assert llm.calls["answer"] == 0
    assert llm.calls["grade"] == 0


def test_direct_answers_say_they_used_no_documents(tmp_path, embedder, chunks):
    llm = FakeAgentLLM(route="DIRECT")
    answer = _agent(tmp_path, embedder, llm, chunks).ask("Translate hello into German")

    assert "not from the indexed documents" in answer.answer


def test_grounded_answers_carry_no_such_note(tmp_path, embedder, chunks):
    llm = FakeAgentLLM(grade="1")
    answer = _agent(tmp_path, embedder, llm, chunks).ask("what is machine learning")

    assert "not from the indexed documents" not in answer.answer


def test_an_unrecognised_route_reply_retrieves(tmp_path, embedder, chunks):
    llm = FakeAgentLLM(route="I would suggest looking it up", grade="1")
    answer = _agent(tmp_path, embedder, llm, chunks).ask("what is machine learning")

    assert answer.sources
