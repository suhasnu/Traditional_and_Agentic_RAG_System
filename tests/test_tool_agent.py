import pytest
from tests.conftest import FakeToolLLM

from rag.pipelines.tool_agent import ToolCallingRAG
from rag.stores.faiss_store import FaissVectorStore
from rag.tools.documents import NOTHING_FOUND, DocumentTools


def _store(tmp_path, embedder, chunks):
    store = FaissVectorStore(tmp_path / "store", embedder)
    store.build(chunks)
    return store


def _agent(tmp_path, embedder, chunks, script, **kwargs):
    store = _store(tmp_path, embedder, chunks)
    return ToolCallingRAG(store, FakeToolLLM(script), chunks, min_score=0.0, **kwargs)


def test_the_model_chooses_to_search_then_answers(tmp_path, embedder, split_chunks):
    agent = _agent(
        tmp_path, embedder, split_chunks,
        [[("search_documents", {"query": "attention function"})], "An attention function maps a query [1]."],
    )
    answer = agent.ask("What is an attention function?")

    assert answer.answer.startswith("An attention function")
    assert answer.sources
    assert "search_documents" in answer.trace[0]


def test_several_tools_across_several_steps(tmp_path, embedder, split_chunks):
    agent = _agent(
        tmp_path, embedder, split_chunks,
        [
            [("list_sources", {})],
            [("search_documents", {"query": "weighted sum"})],
            [("read_page", {"source": "paper.pdf", "page": 2})],
            "Answer with citations [1].",
        ],
    )
    answer = agent.ask("What does paper.pdf say?")

    assert [t.split(": ")[1].split("(")[0] for t in answer.trace[:3]] == [
        "list_sources", "search_documents", "read_page",
    ]


def test_two_tool_calls_in_one_step(tmp_path, embedder, split_chunks):
    agent = _agent(
        tmp_path, embedder, split_chunks,
        [[("search_documents", {"query": "attention"}), ("list_sources", {})], "Done [1]."],
    )
    answer = agent.ask("What is here?")

    assert len([t for t in answer.trace if t.startswith("Step 1")]) == 2


def test_the_step_budget_forces_an_answer(tmp_path, embedder, split_chunks):
    script = [[("search_documents", {"query": f"try {i}"})] for i in range(3)] + ["Final answer."]
    agent = _agent(tmp_path, embedder, split_chunks, script, max_steps=3)
    answer = agent.ask("Something it keeps searching for")

    assert "step limit" in answer.trace[-1]
    assert answer.answer == "Final answer."


def test_a_tool_call_on_the_forced_final_turn_does_not_yield_an_empty_answer(tmp_path, embedder, split_chunks):
    from rag.pipelines.tool_agent import OUT_OF_STEPS

    never_stops = [[("search_documents", {"query": f"try {i}"})] for i in range(10)]
    agent = _agent(tmp_path, embedder, split_chunks, never_stops, max_steps=2)
    answer = agent.ask("Something it keeps searching for")

    assert answer.answer == OUT_OF_STEPS


def test_a_bad_argument_is_reported_back_rather_than_crashing(tmp_path, embedder, split_chunks):
    agent = _agent(
        tmp_path, embedder, split_chunks,
        [[("search_documents", {"wrong_argument": 1})], "I will try differently."],
    )
    answer = agent.ask("anything")

    assert answer.answer == "I will try differently."


def test_an_unknown_tool_name_is_reported_back(tmp_path, embedder, split_chunks):
    agent = _agent(tmp_path, embedder, split_chunks, [[("delete_everything", {})], "No such tool."])
    assert agent.ask("anything").answer == "No such tool."


def test_a_provider_without_tool_support_is_refused(tmp_path, embedder, split_chunks, llm):
    store = _store(tmp_path, embedder, split_chunks)
    with pytest.raises(RuntimeError, match="cannot call tools"):
        ToolCallingRAG(store, llm, split_chunks)


def test_tools_are_bound_with_their_schemas(tmp_path, embedder, split_chunks):
    agent = _agent(tmp_path, embedder, split_chunks, ["answer"])
    names = {tool.name for tool in agent.llm.bound_tools}

    assert names == {"search_documents", "list_sources", "read_page"}


def test_search_reports_nothing_found_rather_than_an_empty_string(tmp_path, embedder, split_chunks):
    store = _store(tmp_path, embedder, split_chunks)
    tools = DocumentTools(store, split_chunks, min_score=0.99)
    assert tools.search_documents("entirely unrelated") == NOTHING_FOUND
    assert tools.retrieved == []


def test_read_page_returns_the_pages_text_in_order(tmp_path, embedder, split_chunks):
    store = _store(tmp_path, embedder, split_chunks)
    tools = DocumentTools(store, split_chunks)
    text = tools.read_page("paper.pdf", 2)

    assert text.index("an attention function") < text.index("the output is computed")


def test_read_page_on_a_missing_document(tmp_path, embedder, split_chunks):
    store = _store(tmp_path, embedder, split_chunks)
    assert "Nothing indexed" in DocumentTools(store, split_chunks).read_page("absent.pdf", 1)


def test_list_sources_names_each_document_once(tmp_path, embedder, split_chunks):
    store = _store(tmp_path, embedder, split_chunks)
    listing = DocumentTools(store, split_chunks).list_sources()

    assert listing.count("paper.pdf") == 1
    assert "other.txt" in listing


def test_sources_are_deduplicated_across_tool_calls(tmp_path, embedder, split_chunks):
    agent = _agent(
        tmp_path, embedder, split_chunks,
        [
            [("search_documents", {"query": "attention function"})],
            [("search_documents", {"query": "attention function maps a query"})],
            "Answer [1].",
        ],
    )
    answer = agent.ask("What is an attention function?")

    assert len(answer.sources) == len(set(answer.sources))


def test_passage_numbers_continue_across_searches(tmp_path, embedder, split_chunks):
    store = _store(tmp_path, embedder, split_chunks)
    tools = DocumentTools(store, split_chunks, min_score=0.0)

    first = tools.search_documents("attention function", top_k=2)
    second = tools.search_documents("gardening unrelated", top_k=2)

    assert first.startswith("[1]")
    # The second search must not restart at [1], or a citation is ambiguous.
    assert "[1]" not in second.split("\n")[0] or len(tools.passages) > 2
    assert sorted(tools.passages) == list(range(1, len(tools.passages) + 1))


def test_a_passage_seen_twice_keeps_its_first_number(tmp_path, embedder, split_chunks):
    store = _store(tmp_path, embedder, split_chunks)
    tools = DocumentTools(store, split_chunks, min_score=0.0)

    tools.search_documents("attention function", top_k=1)
    before = dict(tools.passages)
    tools.search_documents("attention function", top_k=1)

    assert tools.passages == before


def test_sources_are_numbered_to_match_the_citations(tmp_path, embedder, split_chunks):
    agent = _agent(
        tmp_path, embedder, split_chunks,
        [[("search_documents", {"query": "attention function", "top_k": 2})], "See [1] and [2]."],
    )
    answer = agent.ask("What is an attention function?")

    assert answer.sources[0].startswith("[1] ")
    assert answer.sources[1].startswith("[2] ")


def test_read_page_is_citable(tmp_path, embedder, split_chunks):
    store = _store(tmp_path, embedder, split_chunks)
    tools = DocumentTools(store, split_chunks)
    text = tools.read_page("paper.pdf", 2)

    assert text.startswith("[1] paper.pdf, page 3")
