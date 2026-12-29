"""Answer-level scoring by an LLM judge.

RAGAS covers this ground, but it pulls in a large dependency tree and pins its
own LLM clients. The two metrics that matter here, whether an answer is
supported by its context and whether it addresses the question, are a prompt
each, so they are implemented directly against the configured provider.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from ..llm import text_of
from ..logging_setup import get_logger
from ..schema import ScoredChunk

log = get_logger(__name__)

FAITHFULNESS = """Score how well an answer is supported by the context it was given.

Reply with a single number from 0 to 10, nothing else.
10 means every claim follows from the context.
0 means the answer is mostly claims the context does not support.
An answer that correctly states the context lacks the information scores 10.

Context:
{context}

Answer:
{answer}"""

RELEVANCE = """Score how well an answer addresses the question that was asked.

Reply with a single number from 0 to 10, nothing else.
10 means it answers the question directly.
0 means it answers something else.
Judge only whether it is on topic, not whether it is true.

Question: {question}

Answer:
{answer}"""


def parse_score(reply: str) -> float:
    """The judge's 0 to 10 reply as a 0 to 1 score, or 0.0 if it did not give one."""
    match = re.search(r"\d+(?:\.\d+)?", reply)
    if not match:
        log.warning("Judge returned no score: %r", reply[:80])
        return 0.0
    return max(0.0, min(1.0, float(match.group()) / 10.0))


REFUSAL = """Decide whether a response declines to answer.

Reply YES if it says it cannot answer, that the information is not available,
not in the provided documents, or that it would need a source it does not have.
Reply NO if it attempts an answer to the question, even a partial or hedged one.

Reply with one word.

Response:
{answer}"""


class LLMJudge:
    def __init__(self, llm: Any):
        self.llm = llm

    def faithfulness(self, answer: str, retrieved: Sequence[ScoredChunk]) -> float:
        if not retrieved:
            return 0.0
        from ..pipelines.traditional import format_context

        reply = text_of(self.llm.invoke(FAITHFULNESS.format(context=format_context(retrieved), answer=answer)))
        return parse_score(reply)

    def refuses(self, answer: str) -> bool:
        """Whether the response declines, rather than merely citing no source.

        A pipeline that routes a question away from the documents and answers
        from the model's own knowledge has not refused, even though it cites
        nothing, so the absence of sources cannot be the test on its own.
        """
        reply = text_of(self.llm.invoke(REFUSAL.format(answer=answer)))
        return reply.strip().upper().startswith("YES")

    def relevance(self, question: str, answer: str) -> float:
        reply = text_of(self.llm.invoke(RELEVANCE.format(question=question, answer=answer)))
        return parse_score(reply)
