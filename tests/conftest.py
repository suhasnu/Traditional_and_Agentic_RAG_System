import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.schema import Chunk


class FakeEmbedder:
    """Deterministic hashing embedder, so tests need no model download.

    hashlib rather than hash(), whose salt changes between processes.
    """

    name = "fake-embedder"
    dimension = 16

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype="float32")
        for token in text.lower().split():
            bucket = int(hashlib.sha1(token.encode()).hexdigest(), 16)
            vector[bucket % self.dimension] += 1.0
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def encode_documents(self, texts):
        return np.vstack([self._vector(t) for t in texts]).astype("float32")

    def encode_query(self, text):
        return self._vector(text)


class FakeLLM:
    def __init__(self, reply="generated answer"):
        self.reply = reply
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt if isinstance(prompt, str) else str(prompt))

        class Response:
            content = self.reply

        return Response()


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def chunks():
    return [
        Chunk("doc.pdf#0", "attention is all you need transformer", {"source": "doc.pdf", "page": 0}),
        Chunk("doc.pdf#1", "recurrent neural network language model", {"source": "doc.pdf", "page": 3}),
        Chunk("notes.txt#0", "machine learning is a field of study", {"source": "notes.txt"}),
    ]


class FakeReranker:
    """Scores by word overlap, so reranking is testable without a model."""

    def rerank(self, query, results, top_n=None):
        query_terms = set(query.lower().split())
        for result in results:
            terms = set(result.chunk.text.lower().split())
            overlap = len(query_terms & terms) / max(len(query_terms), 1)
            result.components["rerank"] = overlap
            result.score = overlap
        ordered = sorted(results, key=lambda r: r.score, reverse=True)
        return ordered[:top_n] if top_n else ordered


@pytest.fixture
def reranker():
    return FakeReranker()


@pytest.fixture
def split_chunks():
    """Two chunks where a sentence was cut at the boundary."""
    return [
        Chunk("paper.pdf#0", "an attention function maps a query and a set of key value pairs to an output",
              {"source": "paper.pdf", "page": 2, "chunk_index": 0}),
        Chunk("paper.pdf#1", "the output is computed as a weighted sum of the values",
              {"source": "paper.pdf", "page": 2, "chunk_index": 1}),
        Chunk("other.txt#0", "unrelated text about gardening",
              {"source": "other.txt", "chunk_index": 0}),
    ]


class FakeAgentLLM:
    """Answers each agent node by recognising its prompt.

    Keyed on the prompt rather than call order, so a test that changes the
    number of rounds does not have to re-count the scripted replies.
    """

    def __init__(self, route="RETRIEVE", grade=None, rewrite="rewritten query", check="SUPPORTED", answer="generated answer"):
        self.route = route
        self.grade = grade
        self.rewrite = rewrite
        self.check = check
        self.answer = answer
        self.prompts = []
        self.calls = {"route": 0, "grade": 0, "rewrite": 0, "check": 0, "answer": 0}

    def invoke(self, prompt):
        text = prompt if isinstance(prompt, str) else str(prompt)
        self.prompts.append(text)

        if "RETRIEVE, DIRECT or DECLINE" in text:
            self.calls["route"] += 1
            reply = self.route
        elif "filtering search results" in text:
            self.calls["grade"] += 1
            grade = self.grade
            reply = grade.pop(0) if isinstance(grade, list) and grade else (grade if isinstance(grade, str) else "1,2,3,4,5")
        elif "Rewrite it as a better search query" in text:
            self.calls["rewrite"] += 1
            reply = self.rewrite
        elif text.startswith("Check whether an answer"):
            self.calls["check"] += 1
            reply = self.check
        else:
            self.calls["answer"] += 1
            reply = self.answer

        class Response:
            content = reply

        return Response()


@pytest.fixture
def agent_llm():
    return FakeAgentLLM()


class FakeStructuredLLM:
    """A model that enforces schemas, as Claude does through tool calling."""

    def __init__(self, route="retrieve", relevant=None, query="rewritten query", supported=True, answer="generated answer"):
        self.route = route
        self.relevant = [1] if relevant is None else relevant
        self.query = query
        self.supported = supported
        self.answer = answer
        self.structured_calls = []
        self.text_calls = 0

    def with_structured_output(self, schema):
        outer = self

        class Bound:
            def invoke(self, prompt):
                outer.structured_calls.append(schema.__name__)
                if schema.__name__ == "RouteDecision":
                    return schema(route=outer.route)
                if schema.__name__ == "RelevanceGrades":
                    relevant = outer.relevant
                    return schema(relevant=relevant.pop(0) if relevant and isinstance(relevant[0], list) else relevant)
                if schema.__name__ == "RewrittenQuery":
                    return schema(query=outer.query)
                if schema.__name__ == "GroundednessCheck":
                    return schema(supported=outer.supported)
                raise AssertionError(f"unexpected schema {schema.__name__}")

        return Bound()

    def invoke(self, prompt):
        self.text_calls += 1

        class Response:
            content = self.answer

        return Response()


class BrokenStructuredLLM(FakeAgentLLM):
    """Advertises schema support but fails, to exercise the text fallback."""

    def with_structured_output(self, schema):
        class Bound:
            def invoke(self, prompt):
                raise RuntimeError("provider refused the tool call")

        return Bound()


@pytest.fixture
def structured_llm():
    return FakeStructuredLLM()


class FakeToolLLM:
    """Scripted tool-calling model.

    Each scripted step is either a list of tool calls or a final text answer,
    which is how a provider's responses actually alternate.
    """

    def __init__(self, script):
        self.script = list(script)
        self.step = 0
        self.bound_tools = None
        self.seen_messages = []

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        self.seen_messages.append(list(messages))
        action = self.script[self.step] if self.step < len(self.script) else "out of script"
        self.step += 1

        if isinstance(action, list):
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": name, "args": args, "id": f"call-{self.step}-{i}"}
                    for i, (name, args) in enumerate(action)
                ],
            )
        return AIMessage(content=action)
