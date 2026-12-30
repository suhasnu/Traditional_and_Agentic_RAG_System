import pytest

from rag.config import load_config
from rag.observability.usage import Call, TrackedLLM, UsageTracker

PRICES = {"cheap": {"input": 0.1, "output": 0.5}, "dear": {"input": 2.0, "output": 10.0}}


class Response:
    def __init__(self, text="hi", input_tokens=1000, output_tokens=100):
        self.content = text
        self.usage_metadata = {"input_tokens": input_tokens, "output_tokens": output_tokens}


class RecordingLLM:
    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return Response()

    def bind_tools(self, tools):
        return self

    def with_structured_output(self, schema, include_raw=False):
        outer = self

        class Bound:
            def invoke(self, prompt):
                outer.calls += 1
                return {"raw": Response(), "parsed": {"ok": True}, "parsing_error": None}

        return Bound()


def test_cost_follows_the_price_list():
    call = Call("dear", input_tokens=1_000_000, output_tokens=100_000)
    assert call.cost(PRICES) == pytest.approx(2.0 + 1.0)


def test_an_unpriced_model_is_counted_but_not_costed():
    tracker = UsageTracker(prices=PRICES)
    tracker.record("unknown-model", Response())

    assert tracker.input_tokens == 1000
    assert tracker.cost() is None
    assert "unpriced" in tracker.format()


def test_tracking_a_plain_call():
    tracker = UsageTracker(prices=PRICES)
    llm = TrackedLLM(RecordingLLM(), tracker, "cheap")
    llm.invoke("hello")

    assert tracker.summary()["calls"] == 1
    assert tracker.summary()["input_tokens"] == 1000
    assert tracker.cost() == pytest.approx((1000 * 0.1 + 100 * 0.5) / 1_000_000)


def test_structured_calls_are_still_counted():
    tracker = UsageTracker(prices=PRICES)
    llm = TrackedLLM(RecordingLLM(), tracker, "cheap")
    parsed = llm.with_structured_output(dict).invoke("hello")

    assert parsed == {"ok": True}
    # A parsed object alone would have thrown the token counts away.
    assert tracker.summary()["calls"] == 1


def test_a_parsing_failure_is_raised_so_the_caller_can_fall_back():
    class FailingLLM(RecordingLLM):
        def with_structured_output(self, schema, include_raw=False):
            class Bound:
                def invoke(self, prompt):
                    return {"raw": Response(), "parsed": None, "parsing_error": "bad shape"}

            return Bound()

    tracker = UsageTracker(prices=PRICES)
    llm = TrackedLLM(FailingLLM(), tracker, "cheap")

    with pytest.raises(ValueError, match="schema parsing failed"):
        llm.with_structured_output(dict).invoke("hello")
    # The failed attempt still cost money, so it still counts.
    assert tracker.summary()["calls"] == 1


def test_bound_tools_stay_tracked():
    tracker = UsageTracker(prices=PRICES)
    llm = TrackedLLM(RecordingLLM(), tracker, "cheap").bind_tools([])
    llm.invoke("hello")

    assert tracker.summary()["calls"] == 1


def test_totals_are_split_by_model():
    tracker = UsageTracker(prices=PRICES)
    tracker.record("cheap", Response())
    tracker.record("dear", Response())
    grouped = tracker.by_model()

    assert set(grouped) == {"cheap", "dear"}
    assert grouped["dear"]["cost_usd"] > grouped["cheap"]["cost_usd"]


def test_a_response_without_usage_metadata_counts_as_zero():
    tracker = UsageTracker(prices=PRICES)

    class Bare:
        content = "no metadata here"

    tracker.record("cheap", Bare())
    assert tracker.summary() == {"calls": 1, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}


def test_config_ships_prices_for_the_default_models():
    config = load_config()
    assert config.prices[config.llm.model]["input"] > 0
    assert config.prices[config.llm.fast_model]["input"] > 0
