"""Single entry point: python -m rag.cli <command>"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

from .config import load_config
from .logging_setup import get_logger, setup_logging

log = get_logger(__name__)


def cmd_build_index(args) -> None:
    from .embeddings import build_embedder
    from .ingest import chunk_documents, load_all_documents
    from .stores.factory import build_store

    config = load_config()
    if args.force and config.store.backend == "faiss":
        persist_dir = Path(config.persist_dir)
        if persist_dir.exists():
            shutil.rmtree(persist_dir)
            log.info("Removed existing store at %s", persist_dir)

    embedder = build_embedder(config.embedding.model, config.embedding.batch_size)
    store = build_store(config, embedder)
    documents = load_all_documents(config.data_dir)
    store.build(chunk_documents(documents, config.chunking.chunk_size, config.chunking.chunk_overlap))
    store.save()


def cmd_ask(args) -> None:
    from .pipelines.traditional import TraditionalRAG

    config = load_config()
    if args.mode:
        config.retrieval.mode = args.mode
    if args.no_rerank:
        config.rerank.enabled = False

    rag = TraditionalRAG.from_config(config)
    answer = rag.ask(" ".join(args.question), top_k=args.top_k)
    print(answer)
    if args.show_scores:
        print("\nRetrieved:")
        for i, result in enumerate(answer.retrieved, start=1):
            parts = ", ".join(f"{k}={v:.4f}" for k, v in sorted(result.components.items()))
            print(f"  [{i}] {result.chunk.citation():<32} {parts}")


def cmd_agent(args) -> None:
    config = load_config()
    if args.no_grade:
        config.agent.grade_documents = False
    if args.no_check:
        config.agent.check_groundedness = False

    if args.style == "tools":
        from .pipelines.tool_agent import ToolCallingRAG

        pipeline = ToolCallingRAG.from_config(config)
    else:
        from .pipelines.agentic import AgenticRAG

        pipeline = AgenticRAG.from_config(config)

    answer = pipeline.ask(" ".join(args.question))
    if args.show_cost and getattr(pipeline, "usage", None):
        print("Usage:")
        print(pipeline.usage.format())
        print()
    if args.show_trace and answer.trace:
        print("Trace:")
        for step in answer.trace:
            print(f"  {step}")
        print()
    print(answer)


def cmd_evaluate(args) -> None:
    from .evaluation.dataset import load_datasets
    from .evaluation.runner import (
        RETRIEVAL_SETUPS,
        apply_overrides,
        evaluate_answers,
        evaluate_retrieval,
        format_table,
        save_report,
    )

    base = load_config()
    examples = load_datasets(args.dataset)
    if args.limit:
        examples = examples[: args.limit]
    by_provenance = Counter(e.provenance for e in examples)
    log.info("Loaded %d questions from %s (%s)", len(examples), ", ".join(args.dataset),
             ", ".join(f"{n} {kind}" for kind, n in sorted(by_provenance.items())))

    results = []
    if not args.answers_only:
        from .embeddings import build_embedder
        from .stores.factory import build_store

        embedder = build_embedder(base.embedding.model, base.embedding.batch_size)
        store = build_store(base, embedder)
        store.load()

        setups = {args.setup: RETRIEVAL_SETUPS[args.setup]} if args.setup else RETRIEVAL_SETUPS
        for name, overrides in setups.items():
            log.info("Evaluating retrieval setup: %s", name)
            result = evaluate_retrieval(examples, apply_overrides(base, overrides), store)
            result.name = name
            results.append(result)

    if args.answers:
        from .llm import build_llm

        judge_llm = build_llm(base.llm.provider, base.llm.fast_model or base.llm.model,
                              base.llm.temperature, base.llm.max_tokens)
        for pipeline in args.pipelines:
            log.info("Evaluating answers: %s", pipeline)
            results.append(evaluate_answers(examples, base, judge_llm, pipeline))

    table = format_table(results)
    print("\n" + table + "\n")
    if args.save:
        print(f"Saved to {save_report(results, table)}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag", description="Traditional and agentic RAG over your documents")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build-index", help="index the data directory into the configured store")
    build.add_argument("--force", action="store_true", help="delete an existing store first")
    build.set_defaults(func=cmd_build_index)

    ask = subparsers.add_parser("ask", help="answer a question with the traditional pipeline")
    ask.add_argument("question", nargs="+")
    ask.add_argument("--top-k", type=int, default=None)
    ask.add_argument("--mode", choices=["dense", "hybrid"], default=None, help="override the configured retrieval mode")
    ask.add_argument("--no-rerank", action="store_true", help="skip the cross-encoder reranker")
    ask.add_argument("--show-scores", action="store_true", help="print the per-retriever scores of each chunk")
    ask.set_defaults(func=cmd_ask)

    agent = subparsers.add_parser("agent", help="answer a question with the agentic pipeline")
    agent.add_argument("question", nargs="+")
    agent.add_argument("--style", choices=["graph", "tools"], default="graph",
                       help="graph: the fixed corrective loop. tools: the model picks its own tools.")
    agent.add_argument("--show-trace", action="store_true", help="print the decisions the agent made")
    agent.add_argument("--show-cost", action="store_true", help="print tokens and cost for this question")
    agent.add_argument("--no-grade", action="store_true", help="skip relevance grading of retrieved chunks")
    agent.add_argument("--no-check", action="store_true", help="skip the groundedness check on the answer")
    agent.set_defaults(func=cmd_agent)

    evaluate = subparsers.add_parser("evaluate", help="score retrieval and answers against the question set")
    evaluate.add_argument("--dataset", nargs="+",
                          default=["evaluation/questions.json", "evaluation/generated.json"],
                          help="one or more question files, merged")
    evaluate.add_argument("--setup", choices=["dense", "hybrid", "hybrid+rerank"], default=None,
                          help="evaluate one retrieval setup instead of all three")
    evaluate.add_argument("--answers", action="store_true",
                          help="also score answers with an LLM judge, which costs API calls")
    evaluate.add_argument("--pipelines", nargs="+", default=["traditional", "agentic"],
                          choices=["traditional", "agentic", "tools"],
                          help="which answer pipelines to score")
    evaluate.add_argument("--answers-only", action="store_true", help="skip the retrieval metrics")
    evaluate.add_argument("--limit", type=int, default=None,
                          help="score only the first N questions, to keep a trial run cheap")
    evaluate.add_argument("--save", action="store_true", help="write a report to evaluation/results/")
    evaluate.set_defaults(func=cmd_evaluate)

    args = parser.parse_args()
    setup_logging(load_config().logging.level)
    args.func(args)


if __name__ == "__main__":
    main()
