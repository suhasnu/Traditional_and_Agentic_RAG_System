"""Agentic RAG as a corrective loop.

The earlier version routed on a keyword list and generated from whatever came
back. This one asks the model four questions instead: is retrieval needed, is
each retrieved passage actually relevant, should the query be rewritten and
tried again, and is the finished answer supported by the context. The cheap
model does the three judgements, the main model writes the answer.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional, Sequence, TypedDict

from ..config import Config, load_config
from ..llm import text_of as _text_of
from ..logging_setup import get_logger, setup_logging
from ..schema import Answer, ScoredChunk
from . import prompts
from .schemas import GroundednessCheck, RelevanceGrades, RewrittenQuery, RouteDecision
from .traditional import NO_CONTEXT_MESSAGE, confidence_from_scores, format_context

log = get_logger(__name__)

def describe_corpus(chunks: Sequence[Any], limit: int = 25) -> str:
    """A list of the indexed source files, so the router knows what can be found."""
    sources: List[str] = []
    for chunk in chunks:
        if chunk.source not in sources:
            sources.append(chunk.source)
    shown = sources[:limit]
    lines = [f"- {name}" for name in shown]
    if len(sources) > limit:
        lines.append(f"- and {len(sources) - limit} more files")
    return "\n".join(lines)


DECLINE_MESSAGE = (
    "This question needs information the indexed documents cannot contain, such as "
    "current data or events after they were written, so there is nothing here to "
    "answer it from."
)

DIRECT_NOTE = "\n\n(Answered from general knowledge, not from the indexed documents.)"

UNSUPPORTED_NOTE = (
    "\n\nNote: parts of this answer could not be confirmed against the retrieved "
    "passages, so treat it with care."
)


class AgentState(TypedDict, total=False):
    question: str
    route: str
    query: str
    documents: List[ScoredChunk]
    answer: str
    attempts: int
    needs_retrieval: bool
    grounded: bool
    trace: List[str]


def parse_grade(reply: str, count: int) -> List[int]:
    """Indices of the passages the grader kept, zero based.

    Parsing failures keep every passage: losing recall to a malformed reply is
    worse than carrying a weak passage into the prompt.
    """
    cleaned = reply.strip().upper()
    if cleaned.startswith("NONE"):
        return []
    numbers = [int(n) for n in re.findall(r"\d+", reply)]
    kept = sorted({n - 1 for n in numbers if 1 <= n <= count})
    return kept if kept else list(range(count))


class AgenticRAG:
    """The corrective loop. Decisions come back as schemas where the provider
    supports it, and fall back to parsing text where it does not."""

    def __init__(
        self,
        retriever: Any,
        llm: Any,
        fast_llm: Optional[Any] = None,
        top_k: int = 5,
        min_score: float = 0.25,
        max_attempts: int = 2,
        min_relevant: int = 2,
        grade_documents: bool = True,
        check_groundedness: bool = True,
        llm_routing: bool = True,
        corpus_description: str = "",
    ):
        self.retriever = retriever
        self.llm = llm
        self.fast_llm = fast_llm or llm
        self.top_k = top_k
        self.min_score = min_score
        self.max_attempts = max(1, max_attempts)
        self.min_relevant = min_relevant
        self.grade_documents = grade_documents
        self.check_groundedness = check_groundedness
        self.llm_routing = llm_routing
        self.corpus_description = corpus_description or "an unlisted set of documents"
        self.usage = None
        self.graph = self._build_graph()

    @classmethod
    def from_config(cls, config: Optional[Config] = None) -> "AgenticRAG":
        from ..embeddings import build_embedder
        from ..llm import build_llm
        from ..retrieval.factory import build_retriever
        from ..stores.factory import build_store

        config = config or load_config()
        setup_logging(config.logging.level)

        from ..observability.usage import UsageTracker

        tracker = UsageTracker(prices=config.prices)

        embedder = build_embedder(config.embedding.model, config.embedding.batch_size)
        store = build_store(config, embedder)
        store.load()
        retriever = build_retriever(config, store)

        llm = build_llm(config.llm.provider, config.llm.model, config.llm.temperature,
                        config.llm.max_tokens, tracker=tracker)
        fast_llm = build_llm(
            config.llm.provider,
            config.llm.fast_model or config.llm.model,
            config.llm.temperature,
            config.llm.max_tokens,
            tracker=tracker,
        )
        pipeline = cls(
            retriever,
            llm,
            fast_llm,
            top_k=config.retrieval.top_k,
            min_score=config.retrieval.min_score,
            max_attempts=config.agent.max_attempts,
            min_relevant=config.agent.min_relevant,
            grade_documents=config.agent.grade_documents,
            check_groundedness=config.agent.check_groundedness,
            llm_routing=config.agent.llm_routing,
            corpus_description=describe_corpus(store.all_chunks()),
        )
        pipeline.usage = tracker
        return pipeline

    def _structured(self, schema, prompt: str, fallback):
        """One decision from the fast model, as a schema instance.

        Providers that cannot enforce a schema, and transient failures from
        those that can, fall back to the text prompt and its parser. The
        fallback path is the behaviour this agent had before schemas, so it is
        already covered by tests rather than being an untested branch.
        """
        binder = getattr(self.fast_llm, "with_structured_output", None)
        if binder is not None:
            try:
                return binder(schema).invoke(prompt)
            except Exception as exc:
                log.warning("Structured call failed for %s, parsing text instead: %s", schema.__name__, exc)
        return fallback(_text_of(self.fast_llm.invoke(prompt)))

    def _note(self, state: AgentState, message: str) -> List[str]:
        log.info(message)
        return list(state.get("trace", [])) + [message]

    def _route(self, state: AgentState) -> AgentState:
        question = state["question"]
        if not self.llm_routing:
            return {**state, "needs_retrieval": True, "route": "retrieve", "query": question,
                    "trace": self._note(state, "Routing off, retrieving")}

        def from_text(reply: str) -> RouteDecision:
            # Anything unrecognised retrieves: answering from the documents when
            # they were not needed is cheaper than the other way round.
            upper = reply.upper()
            if "DECLINE" in upper:
                return RouteDecision(route="decline")
            if "DIRECT" in upper:
                return RouteDecision(route="direct")
            return RouteDecision(route="retrieve")

        decision = self._structured(
            RouteDecision,
            prompts.ROUTE.format(question=question, corpus=self.corpus_description),
            from_text,
        )
        route = decision.route

        return {
            **state,
            "route": route,
            "needs_retrieval": route == "retrieve",
            "query": question,
            "trace": self._note(state, f"Route: {route}"),
        }

    def _retrieve(self, state: AgentState) -> AgentState:
        query = state.get("query") or state["question"]
        documents = self.retriever.search(query, top_k=self.top_k, min_score=self.min_score)
        attempts = state.get("attempts", 0) + 1
        return {
            **state,
            "documents": documents,
            "attempts": attempts,
            "trace": self._note(state, f"Attempt {attempts}: retrieved {len(documents)} chunks for '{query}'"),
        }

    def _grade(self, state: AgentState) -> AgentState:
        documents = state.get("documents") or []
        if not documents or not self.grade_documents:
            return state

        grades = self._structured(
            RelevanceGrades,
            prompts.GRADE.format(question=state["question"], context=format_context(documents)),
            lambda reply: RelevanceGrades(relevant=[i + 1 for i in parse_grade(reply, len(documents))]),
        )
        kept_indices = sorted({n - 1 for n in grades.relevant if 1 <= n <= len(documents)})
        kept = [documents[i] for i in kept_indices]
        return {
            **state,
            "documents": kept,
            "trace": self._note(state, f"Grader kept {len(kept)} of {len(documents)} chunks"),
        }

    def _rewrite(self, state: AgentState) -> AgentState:
        rewritten = self._structured(
            RewrittenQuery,
            prompts.REWRITE.format(question=state["question"], query=state.get("query", state["question"])),
            lambda reply: RewrittenQuery(query=reply),
        )
        query = rewritten.query.strip() or state["question"]
        return {**state, "query": query, "trace": self._note(state, f"Rewrote query as '{query}'")}

    def _generate(self, state: AgentState) -> AgentState:
        if state.get("route") == "decline":
            return {**state, "answer": DECLINE_MESSAGE, "grounded": True}

        documents = state.get("documents") or []
        if state.get("needs_retrieval") and not documents:
            return {**state, "answer": NO_CONTEXT_MESSAGE, "grounded": True,
                    "trace": self._note(state, "Nothing relevant survived grading")}

        if documents:
            prompt = prompts.GROUNDED_ANSWER.format(
                context=format_context(documents), question=state["question"]
            )
        else:
            prompt = prompts.DIRECT_ANSWER.format(question=state["question"])

        answer = _text_of(self.llm.invoke(prompt))
        # An answer that used no documents says so, so a reader is never left
        # assuming a citation-free answer came from the collection.
        if not documents:
            answer += DIRECT_NOTE
        return {**state, "answer": answer}

    def _check(self, state: AgentState) -> AgentState:
        documents = state.get("documents") or []
        if not documents or not self.check_groundedness or state.get("answer") == NO_CONTEXT_MESSAGE:
            return {**state, "grounded": True}

        check = self._structured(
            GroundednessCheck,
            prompts.GROUNDED_CHECK.format(context=format_context(documents), answer=state["answer"]),
            lambda reply: GroundednessCheck(supported="UNSUPPORTED" not in reply.upper()),
        )
        grounded = check.supported
        answer = state["answer"] if grounded else state["answer"] + UNSUPPORTED_NOTE
        return {
            **state,
            "answer": answer,
            "grounded": grounded,
            "trace": self._note(state, f"Groundedness: {'supported' if grounded else 'unsupported'}"),
        }

    def _route_edge(self, state: AgentState) -> str:
        return "retrieve" if state.get("route") == "retrieve" else "generate"

    def _after_grade(self, state: AgentState) -> str:
        documents = state.get("documents") or []
        if len(documents) >= self.min_relevant:
            return "generate"
        if state.get("attempts", 0) < self.max_attempts:
            return "rewrite"
        return "generate"

    def _build_graph(self):
        from langgraph.graph import END, StateGraph

        workflow = StateGraph(AgentState)
        workflow.add_node("route", self._route)
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("grade", self._grade)
        workflow.add_node("rewrite", self._rewrite)
        workflow.add_node("generate", self._generate)
        workflow.add_node("check", self._check)

        workflow.set_entry_point("route")
        workflow.add_conditional_edges("route", self._route_edge, {"retrieve": "retrieve", "generate": "generate"})
        workflow.add_edge("retrieve", "grade")
        workflow.add_conditional_edges("grade", self._after_grade, {"generate": "generate", "rewrite": "rewrite"})
        workflow.add_edge("rewrite", "retrieve")
        workflow.add_edge("generate", "check")
        workflow.add_edge("check", END)
        return workflow.compile()

    def ask(self, question: str) -> Answer:
        result = self.graph.invoke(
            {"question": question, "query": question, "documents": [], "answer": "",
             "attempts": 0, "trace": [], "route": "retrieve"}
        )
        documents = result.get("documents") or []
        return Answer(
            question=question,
            answer=result.get("answer", ""),
            sources=list(dict.fromkeys(d.chunk.citation() for d in documents)),
            confidence=confidence_from_scores(documents),
            retrieved=documents,
            trace=result.get("trace", []),
        )
