"""Run the question set against several configurations and compare them."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..config import Config, load_config
from ..logging_setup import get_logger
from .dataset import QAExample, load_dataset
from .metrics import hit_rate, mean, ndcg, precision, recall, reciprocal_rank, relevance_flags

log = get_logger(__name__)

RESULTS_DIR = Path("evaluation/results")

# Each entry changes only what it names, so the comparison isolates one factor.
RETRIEVAL_SETUPS: Dict[str, Dict[str, Any]] = {
    "dense": {"retrieval.mode": "dense", "rerank.enabled": False},
    "hybrid": {"retrieval.mode": "hybrid", "rerank.enabled": False},
    "hybrid+rerank": {"retrieval.mode": "hybrid", "rerank.enabled": True},
}


@dataclass
class SetupResult:
    name: str
    metrics: Dict[str, float] = field(default_factory=dict)
    per_question: List[Dict[str, Any]] = field(default_factory=list)


def apply_overrides(config: Config, overrides: Dict[str, Any]) -> Config:
    import copy

    config = copy.deepcopy(config)
    for path, value in overrides.items():
        section, _, field_name = path.partition(".")
        setattr(getattr(config, section), field_name, value)
    return config


def evaluate_retrieval(
    examples: Sequence[QAExample],
    config: Config,
    store,
    page_tolerance: int = 1,
) -> SetupResult:
    from ..retrieval.factory import build_retriever

    retriever = build_retriever(config, store)
    top_k = config.retrieval.top_k

    hits, precisions, recalls, rrs, ndcgs, refusals = [], [], [], [], [], []
    per_question: List[Dict[str, Any]] = []

    for example in examples:
        results = retriever.search(example.question, top_k=top_k, min_score=config.retrieval.min_score)

        if example.unanswerable:
            # For retrieval alone the only available signal is whether anything
            # cleared the threshold. Named for what it measures.
            empty = len(results) == 0
            refusals.append(1.0 if empty else 0.0)
            per_question.append({"id": example.id, "unanswerable": True, "no_results": empty})
            continue

        flags = relevance_flags(results, example.relevant, page_tolerance)
        hits.append(hit_rate(flags))
        precisions.append(precision(flags))
        recalls.append(recall(results, example.relevant, page_tolerance))
        rrs.append(reciprocal_rank(flags))
        ndcgs.append(ndcg(flags, len(example.relevant)))
        per_question.append(
            {
                "id": example.id,
                "hit": bool(any(flags)),
                "rank": flags.index(1) + 1 if any(flags) else None,
                "retrieved": [r.chunk.citation() for r in results],
            }
        )

    metrics = {
        f"hit_rate@{top_k}": mean(hits),
        f"recall@{top_k}": mean(recalls),
        "mrr": mean(rrs),
        f"ndcg@{top_k}": mean(ndcgs),
        f"precision@{top_k}": mean(precisions),
    }
    if refusals:
        metrics["empty_on_unanswerable"] = mean(refusals)
    return SetupResult(name=config.retrieval.mode, metrics=metrics, per_question=per_question)


def evaluate_answers(
    examples: Sequence[QAExample],
    config: Config,
    judge_llm: Any,
    pipeline: str = "traditional",
) -> SetupResult:
    from .judge import LLMJudge

    if pipeline == "agentic":
        from ..pipelines.agentic import AgenticRAG

        rag = AgenticRAG.from_config(config)
    elif pipeline == "tools":
        from ..pipelines.tool_agent import ToolCallingRAG

        rag = ToolCallingRAG.from_config(config)
    else:
        from ..pipelines.traditional import TraditionalRAG

        rag = TraditionalRAG.from_config(config)

    judge = LLMJudge(judge_llm)
    faithfulness, relevance_scores, refusals = [], [], []
    per_question: List[Dict[str, Any]] = []
    tracker = getattr(rag, "usage", None)
    steps: List[float] = []

    for example in examples:
        if tracker is not None:
            before = len(tracker.calls)
        answer = rag.ask(example.question)
        if tracker is not None:
            steps.append(len(tracker.calls) - before)

        if example.unanswerable:
            # Citing no source is not the same as declining, so ask the judge
            # whether the response actually refuses.
            refused = (not answer.sources) and judge.refuses(answer.answer)
            refusals.append(1.0 if refused else 0.0)
            per_question.append(
                {"id": example.id, "unanswerable": True, "refused": refused,
                 "cited_sources": bool(answer.sources), "answer": answer.answer[:200]}
            )
            continue

        faith = judge.faithfulness(answer.answer, answer.retrieved)
        rel = judge.relevance(example.question, answer.answer)
        faithfulness.append(faith)
        relevance_scores.append(rel)
        per_question.append(
            {"id": example.id, "faithfulness": faith, "relevance": rel, "sources": answer.sources}
        )

    metrics = {"faithfulness": mean(faithfulness), "answer_relevance": mean(relevance_scores)}
    if refusals:
        metrics["refusal_accuracy"] = mean(refusals)
    if tracker is not None and tracker.calls:
        # Judge calls are not the pipeline's own, so they are excluded by
        # counting only what the pipeline's tracker saw.
        metrics["calls_per_question"] = mean(steps)
        total = tracker.cost()
        if total is not None:
            metrics["cost_per_question"] = total / max(len(examples), 1)
        metrics["tokens_per_question"] = (tracker.input_tokens + tracker.output_tokens) / max(len(examples), 1)
    return SetupResult(name=pipeline, metrics=metrics, per_question=per_question)


def _cell(name: str, value: float) -> str:
    if name.startswith("cost"):
        return f"${value:.4f}"
    if "tokens" in name or "calls" in name:
        return f"{value:,.0f}"
    return f"{value:.3f}"


def format_table(results: Sequence[SetupResult]) -> str:
    columns: List[str] = []
    for result in results:
        for key in result.metrics:
            if key not in columns:
                columns.append(key)

    header = "| setup | " + " | ".join(columns) + " |"
    divider = "| --- " * (len(columns) + 1) + "|"
    # Retrieval and answer runs report different metrics, so a blank cell means
    # "not measured here" rather than zero.
    rows = [
        "| " + result.name + " | "
        + " | ".join(_cell(c, result.metrics[c]) if c in result.metrics else "-" for c in columns)
        + " |"
        for result in results
    ]
    return "\n".join([header, divider, *rows])


def save_report(results: Sequence[SetupResult], table: str, directory: Path = RESULTS_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")

    (directory / f"{stamp}.json").write_text(
        json.dumps(
            [{"setup": r.name, "metrics": r.metrics, "per_question": r.per_question} for r in results],
            indent=1,
        ),
        encoding="utf-8",
    )
    report = directory / f"{stamp}.md"
    report.write_text(f"# Evaluation {stamp}\n\n{table}\n", encoding="utf-8")
    return report
