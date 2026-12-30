"""Typed configuration loaded from config.yaml, with environment overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv

load_dotenv()

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
ENV_PREFIX = "RAG_"


@dataclass
class ChunkingConfig:
    chunk_size: int = 1000
    chunk_overlap: int = 200


@dataclass
class StoreConfig:
    backend: str = "faiss"
    collection: str = "documents"
    chroma_dir: str = "data/vector_store"


@dataclass
class EmbeddingConfig:
    model: str = "all-MiniLM-L6-v2"
    batch_size: int = 32


@dataclass
class RetrievalConfig:
    mode: str = "hybrid"
    top_k: int = 5
    # Fetched from each retriever before fusion, then narrowed back to top_k.
    candidates: int = 20
    min_score: float = 0.25
    rrf_k: int = 60
    neighbour_window: int = 1


@dataclass
class RerankConfig:
    enabled: bool = True
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass
class LLMConfig:
    provider: str = "anthropic"
    model: str = "claude-sonnet-5-5"
    fast_model: str = "claude-haiku-5-5"
    # None means the provider default. Recent Claude models reject any other value.
    temperature: Optional[float] = None
    max_tokens: int = 1024


@dataclass
class AgentConfig:
    # Retrieval rounds, counting the first. Bounds the self-correction loop.
    max_attempts: int = 2
    # Graded-relevant chunks below which the query is rewritten and retried.
    min_relevant: int = 2
    # Tool-calling pipeline: how many rounds of tool calls before it must answer.
    max_steps: int = 6
    grade_documents: bool = True
    check_groundedness: bool = True
    llm_routing: bool = True


# Dollars per million tokens. Models not listed are counted but not priced.
DEFAULT_PRICES: Dict[str, Dict[str, float]] = {
    "claude-sonnet-5-5": {"input": 2.0, "output": 10.0},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50},
    "claude-opus-5-5": {"input": 5.0, "output": 25.0},
}


@dataclass
class LoggingConfig:
    level: str = "INFO"


@dataclass
class Config:
    data_dir: str = "data"
    persist_dir: str = "faiss_store"
    chunking: ChunkingConfig = None
    store: StoreConfig = None
    embedding: EmbeddingConfig = None
    retrieval: RetrievalConfig = None
    rerank: RerankConfig = None
    agent: AgentConfig = None
    llm: LLMConfig = None
    prices: Dict[str, Dict[str, float]] = None
    logging: LoggingConfig = None

    def __post_init__(self):
        self.chunking = self.chunking or ChunkingConfig()
        self.store = self.store or StoreConfig()
        self.embedding = self.embedding or EmbeddingConfig()
        self.retrieval = self.retrieval or RetrievalConfig()
        self.rerank = self.rerank or RerankConfig()
        self.agent = self.agent or AgentConfig()
        self.prices = self.prices or dict(DEFAULT_PRICES)
        self.llm = self.llm or LLMConfig()
        self.logging = self.logging or LoggingConfig()


_SECTIONS = {
    "chunking": ChunkingConfig,
    "store": StoreConfig,
    "embedding": EmbeddingConfig,
    "retrieval": RetrievalConfig,
    "rerank": RerankConfig,
    "agent": AgentConfig,
    "llm": LLMConfig,
    "logging": LoggingConfig,
}


def _coerce(value: str, target: Any) -> Any:
    if value.lower() in {"null", "none", ""}:
        return None
    if target is None:
        try:
            return float(value)
        except ValueError:
            return value
    if isinstance(target, bool):
        return value.lower() in {"1", "true", "yes"}
    if isinstance(target, int):
        return int(value)
    if isinstance(target, float):
        return float(value)
    return value


def _build_section(cls, raw: Dict[str, Any]):
    known = {f.name for f in fields(cls)}
    section = cls(**{k: v for k, v in (raw or {}).items() if k in known})
    for f in fields(cls):
        env_value = os.getenv(f"{ENV_PREFIX}{f.name.upper()}")
        if env_value is not None:
            setattr(section, f.name, _coerce(env_value, getattr(section, f.name)))
    return section


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    raw: Dict[str, Any] = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    cfg = Config(
        data_dir=os.getenv(f"{ENV_PREFIX}DATA_DIR", raw.get("data_dir", "data")),
        persist_dir=os.getenv(f"{ENV_PREFIX}PERSIST_DIR", raw.get("persist_dir", "faiss_store")),
        prices={**DEFAULT_PRICES, **(raw.get("prices") or {})},
        **{name: _build_section(cls, raw.get(name)) for name, cls in _SECTIONS.items()},
    )
    return cfg
