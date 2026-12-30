"""A tool-calling agent over the document collection.

The graph pipeline decides for the model: retrieve, then grade, then generate.
Here the model decides for itself, choosing which tool to call and when to stop.
That is more flexible and less predictable, which is the trade this pipeline
exists to make visible.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..config import Config, load_config
from ..llm import text_of
from ..logging_setup import get_logger, setup_logging
from ..schema import Answer, ScoredChunk
from ..tools.documents import DocumentTools
from .traditional import confidence_from_scores

log = get_logger(__name__)

SYSTEM = """You answer questions from a collection of documents, using the tools provided.

The collection contains:
{corpus}

Rules:
- Search before answering. Do not answer a factual question from your own
  knowledge, even when you are sure of it. The documents are the authority.
- Cite the passages you used as [1], [2], matching the numbers a search returned.
  The numbers run continuously across searches, so never renumber them.
- Do not write a source list of your own at the end. The citations in the text
  are enough, the list is added for you.
- If searching twice with different wording finds nothing relevant, say the
  collection does not cover the question. Do not fall back on what you know.
- If the question needs information no document could hold, such as current
  data, say so plainly.
- Keep searching until you can answer, but do not repeat the same query."""


OUT_OF_STEPS = (
    "This question took more search steps than the limit allows, so there is no "
    "settled answer. Try asking it more specifically."
)


class ToolCallingRAG:
    def __init__(
        self,
        retriever: Any,
        llm: Any,
        chunks: Any,
        max_steps: int = 6,
        min_score: Optional[float] = None,
        corpus_description: str = "",
    ):
        self.tools = DocumentTools(retriever, chunks, min_score)
        self.specs = {spec["name"]: spec for spec in self.tools.specs()}
        self.max_steps = max(1, max_steps)
        self.corpus_description = corpus_description or "an unlisted set of documents"
        self.usage = None
        self.llm = self._bind(llm)

    def _bind(self, llm: Any) -> Any:
        binder = getattr(llm, "bind_tools", None)
        if binder is None:
            raise RuntimeError(
                "This provider cannot call tools. Use the graph pipeline instead: rag.cli agent"
            )
        from langchain_core.tools import StructuredTool

        bound_tools = [
            StructuredTool.from_function(
                func=spec["fn"],
                name=spec["name"],
                description=spec["description"],
                args_schema=spec["args_schema"],
            )
            for spec in self.specs.values()
        ]
        return binder(bound_tools)

    @classmethod
    def from_config(cls, config: Optional[Config] = None) -> "ToolCallingRAG":
        from ..embeddings import build_embedder
        from ..llm import build_llm
        from ..retrieval.factory import build_retriever
        from ..stores.factory import build_store
        from .agentic import describe_corpus

        config = config or load_config()
        setup_logging(config.logging.level)

        from ..observability.usage import UsageTracker

        tracker = UsageTracker(prices=config.prices)

        embedder = build_embedder(config.embedding.model, config.embedding.batch_size)
        store = build_store(config, embedder)
        store.load()
        chunks = store.all_chunks()

        pipeline = cls(
            retriever=build_retriever(config, store),
            llm=build_llm(config.llm.provider, config.llm.model, config.llm.temperature,
                          config.llm.max_tokens, tracker=tracker),
            chunks=chunks,
            max_steps=config.agent.max_steps,
            min_score=config.retrieval.min_score,
            corpus_description=describe_corpus(chunks),
        )
        pipeline.usage = tracker
        return pipeline

    def _run_tool(self, call: Dict[str, Any]) -> str:
        spec = self.specs.get(call["name"])
        if spec is None:
            return f"No tool named {call['name']}."
        try:
            return str(spec["fn"](**(call.get("args") or {})))
        except Exception as exc:
            # The error goes back to the model rather than ending the run, so it
            # can correct a bad argument the way a person would.
            log.warning("Tool %s failed: %s", call["name"], exc)
            return f"That call failed: {exc}"

    def ask(self, question: str) -> Answer:
        from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

        self.tools.reset()
        messages: List[Any] = [
            SystemMessage(content=SYSTEM.format(corpus=self.corpus_description)),
            HumanMessage(content=question),
        ]
        trace: List[str] = []

        for step in range(1, self.max_steps + 1):
            response = self.llm.invoke(messages)
            messages.append(response)
            calls = getattr(response, "tool_calls", None) or []

            if not calls:
                trace.append(f"Step {step}: answered")
                return self._answer(question, text_of(response), trace)

            for call in calls:
                arguments = ", ".join(f"{k}={v!r}" for k, v in (call.get("args") or {}).items())
                trace.append(f"Step {step}: {call['name']}({arguments})")
                log.info(trace[-1])
                messages.append(ToolMessage(content=self._run_tool(call), tool_call_id=call.get("id", "")))

        # The step budget is a guard against a loop, not a normal exit, so the
        # answer says it was cut short rather than pretending to be complete.
        trace.append(f"Stopped at the {self.max_steps} step limit")
        final = text_of(self.llm.invoke(messages + [HumanMessage(
            content="Answer now from what you have found, or say the collection does not cover this."
        )]))
        # A model that answers the forced turn with another tool call leaves no
        # text at all, which must not surface as an empty answer.
        if not final:
            final = OUT_OF_STEPS
        return self._answer(question, final, trace)

    def _answer(self, question: str, text: str, trace: List[str]) -> Answer:
        passages = self.tools.passages
        # Numbered to match what the model saw, so a citation of [2] in the
        # answer and the second entry of this list are the same passage.
        sources = [f"[{n}] {passages[n].chunk.citation()}" for n in sorted(passages)]
        scored = [r for r in passages.values() if r.score > 0]

        return Answer(
            question=question,
            answer=text,
            sources=sources,
            confidence=confidence_from_scores(scored),
            retrieved=self.tools.retrieved,
            trace=trace,
        )
