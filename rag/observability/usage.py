"""Token and cost accounting.

Every call a pipeline makes goes through a wrapper that records the model, the
tokens in and out, and what that cost. Without this, "the tool agent is more
expensive" is a guess, and the whole point of the evaluation harness is not to
guess.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..logging_setup import get_logger

log = get_logger(__name__)


@dataclass
class Call:
    model: str
    input_tokens: int
    output_tokens: int

    def cost(self, prices: Dict[str, Dict[str, float]]) -> Optional[float]:
        price = prices.get(self.model)
        if price is None:
            return None
        return (self.input_tokens * price["input"] + self.output_tokens * price["output"]) / 1_000_000


@dataclass
class UsageTracker:
    """Totals for one run, or for a whole evaluation."""

    prices: Dict[str, Dict[str, float]] = field(default_factory=dict)
    calls: List[Call] = field(default_factory=list)

    def record(self, model: str, response: Any) -> None:
        usage = getattr(response, "usage_metadata", None) or {}
        self.calls.append(
            Call(
                model=model,
                input_tokens=int(usage.get("input_tokens", 0)),
                output_tokens=int(usage.get("output_tokens", 0)),
            )
        )

    def reset(self) -> None:
        self.calls = []

    @property
    def input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls)

    def cost(self) -> Optional[float]:
        """Total in dollars, or None if any model used has no price listed."""
        costs = [c.cost(self.prices) for c in self.calls]
        if any(cost is None for cost in costs):
            return None
        return sum(costs)

    def summary(self) -> Dict[str, Any]:
        return {
            "calls": len(self.calls),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost(),
        }

    def by_model(self) -> Dict[str, Dict[str, Any]]:
        grouped: Dict[str, Dict[str, Any]] = {}
        for call in self.calls:
            entry = grouped.setdefault(call.model, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
            entry["calls"] += 1
            entry["input_tokens"] += call.input_tokens
            entry["output_tokens"] += call.output_tokens
        for model, entry in grouped.items():
            price = self.prices.get(model)
            entry["cost_usd"] = (
                None if price is None
                else (entry["input_tokens"] * price["input"] + entry["output_tokens"] * price["output"]) / 1_000_000
            )
        return grouped

    def format(self) -> str:
        lines = []
        for model, entry in sorted(self.by_model().items()):
            cost = "unpriced" if entry["cost_usd"] is None else f"${entry['cost_usd']:.4f}"
            lines.append(
                f"  {model:22} {entry['calls']:3} calls  "
                f"{entry['input_tokens']:>8} in  {entry['output_tokens']:>6} out  {cost}"
            )
        total = self.cost()
        lines.append(f"  {'total':22} {len(self.calls):3} calls  "
                     f"{self.input_tokens:>8} in  {self.output_tokens:>6} out  "
                     f"{'unpriced' if total is None else f'${total:.4f}'}")
        return "\n".join(lines)


class TrackedLLM:
    """A chat model that reports what each call cost.

    Wraps rather than subclasses, because the object returned by bind_tools or
    with_structured_output is a different runnable each time and has to be
    wrapped again to stay counted.
    """

    def __init__(self, llm: Any, tracker: UsageTracker, model: str):
        self._llm = llm
        self._tracker = tracker
        self._model = model

    def invoke(self, messages: Any) -> Any:
        response = self._llm.invoke(messages)
        self._tracker.record(self._model, response)
        return response

    def bind_tools(self, tools: Any) -> "TrackedLLM":
        return TrackedLLM(self._llm.bind_tools(tools), self._tracker, self._model)

    def with_structured_output(self, schema: Any) -> Any:
        # include_raw keeps the underlying message, and with it the token
        # counts, which a parsed object alone would throw away.
        bound = self._llm.with_structured_output(schema, include_raw=True)
        tracker, model = self._tracker, self._model

        class Bound:
            def invoke(self, prompt: Any) -> Any:
                result = bound.invoke(prompt)
                if isinstance(result, dict):
                    tracker.record(model, result.get("raw"))
                    if result.get("parsing_error"):
                        raise ValueError(f"schema parsing failed: {result['parsing_error']}")
                    return result["parsed"]
                return result

        return Bound()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._llm, name)
