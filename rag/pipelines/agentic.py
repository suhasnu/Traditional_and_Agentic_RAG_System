"""Agentic RAG: a LangGraph state graph that decides whether to retrieve.

This is the behaviour the notebook had, as an importable graph. The routing is
still a keyword heuristic, which the next version replaces with an LLM grader.
"""

from __future__ import annotations

from typing import Any, List, Optional, TypedDict

from ..config import Config, load_config
from ..logging_setup import get_logger, setup_logging
from ..schema import Answer, ScoredChunk

log = get_logger(__name__)

RETRIEVAL_KEYWORDS = ("what", "how", "explain", "describe", "tell me", "why", "when", "which")

GROUNDED_PROMPT = """Answer the question using only the context below.
Cite the numbered blocks you used as [1], [2] and so on.

Context:
{context}

Question: {question}

Answer:"""

DIRECT_PROMPT = "Answer the following question: {question}"


class AgentState(TypedDict, total=False):
    question: str
    documents: List[ScoredChunk]
    answer: str
    needs_retrieval: bool


class AgenticRAG:
    def __init__(self, retriever: Any, llm: Any, top_k: int = 5, min_score: float = 0.25):
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score
        self.graph = self._build_graph()

    @classmethod
    def from_config(cls, config: Optional[Config] = None) -> "AgenticRAG":
        from ..embeddings import build_embedder
        from ..llm import build_llm
        from ..retrieval.factory import build_retriever
        from ..stores.factory import build_store

        config = config or load_config()
        setup_logging(config.logging.level)

        embedder = build_embedder(config.embedding.model, config.embedding.batch_size)
        store = build_store(config, embedder)
        store.load()
        llm = build_llm(config.llm.provider, config.llm.model, config.llm.temperature, config.llm.max_tokens)
        retriever = build_retriever(config, store)
        return cls(retriever, llm, config.retrieval.top_k, config.retrieval.min_score)

    def _decide(self, state: AgentState) -> AgentState:
        question = state["question"].lower()
        needs_retrieval = any(keyword in question for keyword in RETRIEVAL_KEYWORDS)
        log.info("Retrieval needed: %s", needs_retrieval)
        return {**state, "needs_retrieval": needs_retrieval}

    def _retrieve(self, state: AgentState) -> AgentState:
        documents = self.retriever.search(state["question"], top_k=self.top_k, min_score=self.min_score)
        log.info("Retrieved %d chunks", len(documents))
        return {**state, "documents": documents}

    def _generate(self, state: AgentState) -> AgentState:
        from .traditional import format_context

        documents = state.get("documents") or []
        if documents:
            prompt = GROUNDED_PROMPT.format(context=format_context(documents), question=state["question"])
        else:
            prompt = DIRECT_PROMPT.format(question=state["question"])

        response = self.llm.invoke(prompt)
        return {**state, "answer": getattr(response, "content", str(response)).strip()}

    @staticmethod
    def _route(state: AgentState) -> str:
        return "retrieve" if state.get("needs_retrieval") else "generate"

    def _build_graph(self):
        from langgraph.graph import END, StateGraph

        workflow = StateGraph(AgentState)
        workflow.add_node("decide", self._decide)
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("generate", self._generate)

        workflow.set_entry_point("decide")
        workflow.add_conditional_edges("decide", self._route, {"retrieve": "retrieve", "generate": "generate"})
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)
        return workflow.compile()

    def ask(self, question: str) -> Answer:
        from .traditional import confidence_from_scores

        result = self.graph.invoke({"question": question, "documents": [], "answer": "", "needs_retrieval": False})
        documents = result.get("documents") or []
        return Answer(
            question=question,
            answer=result.get("answer", ""),
            sources=list(dict.fromkeys(d.chunk.citation() for d in documents)),
            confidence=confidence_from_scores(documents),
            retrieved=documents,
        )
