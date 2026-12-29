"""The question set an evaluation run is scored against."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

DEFAULT_DATASET = Path("evaluation/questions.json")


@dataclass
class Relevant:
    source: str
    page: Optional[int] = None

    def matches(self, chunk, page_tolerance: int = 1) -> bool:
        if chunk.source != self.source:
            return False
        if self.page is None or chunk.page is None:
            return True
        # A fact can straddle a page break, and neighbour expansion already
        # pulls in the chunk next door, so the page either side counts.
        return abs(chunk.page - self.page) <= page_tolerance


@dataclass
class QAExample:
    id: str
    question: str
    relevant: List[Relevant] = field(default_factory=list)
    # True for questions the corpus cannot answer. These score refusal, not recall.
    unanswerable: bool = False
    note: str = ""
    # "hand" or "generated", so a result can be read separately for each.
    provenance: str = "hand"

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "QAExample":
        return cls(
            id=raw["id"],
            question=raw["question"],
            relevant=[Relevant(**item) for item in raw.get("relevant", [])],
            unanswerable=bool(raw.get("unanswerable", False)),
            note=raw.get("note", ""),
            provenance=raw.get("provenance", "hand"),
        )


def load_dataset(path: str | Path = DEFAULT_DATASET) -> List[QAExample]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No question set at {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [QAExample.from_dict(item) for item in raw["questions"]]


def load_datasets(paths: Sequence[str | Path]) -> List[QAExample]:
    """Several question files as one set, keeping the first of any repeated id."""
    examples: List[QAExample] = []
    seen = set()
    for path in paths:
        for example in load_dataset(path):
            if example.id in seen:
                continue
            seen.add(example.id)
            examples.append(example)
    return examples
