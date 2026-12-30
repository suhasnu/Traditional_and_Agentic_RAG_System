"""Traditional retrieve-then-generate pipeline with citations and confidence."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

from ..config import Config, load_config
from ..llm import text_of
from ..logging_setup import get_logger, setup_logging
from ..schema import Answer, ScoredChunk

log = get_logger(__name__)

ANSWER_PROMPT = """Answer the question using only the context below.
Each context block is numbered. Cite the blocks you used as [1], [2] and so on.
If the context does not contain the answer, say that it does not.

Context:
{context}

Question: {question}

Answer:"""

NO_CONTEXT_MESSAGE = (
    "No passage in the indexed documents was relevant enough to answer this question."
)


def format_context(results: Sequence[ScoredChunk]) -> str:
    blocks = []
    for i, result in enumerate(results, start=1):
        blocks.append(f"[{i}] ({result.chunk.citation()})\n{result.chunk.text}")
    return "\n\n".join(blocks)


def confidence_from_scores(results: Sequence[ScoredChunk]) -> float:
    if not results:
        return 0.0
    scores = [r.score for r in results]
    # Average of the retrieved similarities, weighted towards the best match,
    # which is what the answer mostly rests on.
    best = max(scores)
    mean = sum(scores) / len(scores)
    return round(max(0.0, min(1.0, 0.6 * best + 0.4 * mean)), 4)


class TraditionalRAG:
    def __init__(self, retriever: Any, llm: Any, top_k: int = 5, min_score: float = 0.25):
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score
        self.history: List[Answer] = []
        self.usage = None

    @classmethod
    def from_config(cls, config: Optional[Config] = None) -> "TraditionalRAG":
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
        if store.exists_on_disk():
            store.load()
        else:
            from ..ingest.chunking import chunk_documents
            from ..ingest.loaders import load_all_documents

            log.info("No %s store found, building it from %s", config.store.backend, config.data_dir)
            documents = load_all_documents(config.data_dir)
            store.build(chunk_documents(documents, config.chunking.chunk_size, config.chunking.chunk_overlap))
            store.save()

        llm = build_llm(
            config.llm.provider,
            config.llm.model,
            config.llm.temperature,
            config.llm.max_tokens,
            tracker=tracker,
        )
        retriever = build_retriever(config, store)
        pipeline = cls(retriever, llm, config.retrieval.top_k, config.retrieval.min_score)
        pipeline.usage = tracker
        return pipeline

    def retrieve(self, question: str, top_k: Optional[int] = None) -> List[ScoredChunk]:
        return self.retriever.search(question, top_k=top_k or self.top_k, min_score=self.min_score)

    def ask(self, question: str, top_k: Optional[int] = None) -> Answer:
        results = self.retrieve(question, top_k)
        if not results:
            answer = Answer(question=question, answer=NO_CONTEXT_MESSAGE, sources=[], confidence=0.0)
            self.history.append(answer)
            return answer

        prompt = ANSWER_PROMPT.format(context=format_context(results), question=question)
        response = self.llm.invoke(prompt)
        text = text_of(response)

        answer = Answer(
            question=question,
            answer=text,
            sources=list(dict.fromkeys(r.chunk.citation() for r in results)),
            confidence=confidence_from_scores(results),
            retrieved=results,
        )
        self.history.append(answer)
        return answer
