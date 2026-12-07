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
