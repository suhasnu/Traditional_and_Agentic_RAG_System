"""Single entry point: python -m rag.cli <command>"""

from __future__ import annotations

import argparse
import shutil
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
    from .pipelines.agentic import AgenticRAG

    config = load_config()
    if args.no_grade:
        config.agent.grade_documents = False
    if args.no_check:
        config.agent.check_groundedness = False

    answer = AgenticRAG.from_config(config).ask(" ".join(args.question))
    if args.show_trace and answer.trace:
        print("Trace:")
        for step in answer.trace:
            print(f"  {step}")
        print()
    print(answer)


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
    agent.add_argument("--show-trace", action="store_true", help="print the decisions the agent made")
    agent.add_argument("--no-grade", action="store_true", help="skip relevance grading of retrieved chunks")
    agent.add_argument("--no-check", action="store_true", help="skip the groundedness check on the answer")
    agent.set_defaults(func=cmd_agent)

    args = parser.parse_args()
    setup_logging(load_config().logging.level)
    args.func(args)


if __name__ == "__main__":
    main()
