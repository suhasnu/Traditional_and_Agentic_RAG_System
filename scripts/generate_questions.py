"""Generate evaluation questions from indexed chunks.

Hand-labelling enough questions for a few thousand chunks is not practical, so
each question is written from one chunk and labelled with that chunk's source.
The label is therefore known by construction rather than judged.

The bias this introduces is real and worth stating: a question written from a
passage uses that passage's vocabulary, which makes retrieval easier than a
question a person would ask cold. Treat generated questions as a regression
test that catches changes in retrieval, and the hand-written ones as the
harder, more honest measure.

    python scripts/generate_questions.py --count 45 --out evaluation/generated.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.config import load_config
from rag.llm import build_llm, text_of
from rag.logging_setup import get_logger, setup_logging

log = get_logger(__name__)

PROMPT = """Write one question that this passage answers.

Rules:
- It must be answerable from this passage alone.
- Name the paper, model or method the passage is about, so the question is not
  ambiguous in a collection of similar papers.
- Ask about something specific: a number, a name, a method, a result. Not "what
  is this passage about".
- Do not refer to "the passage", "the text" or "the document". A reader must be
  able to ask it cold.
- If the passage is a reference list, a table of contents, author affiliations
  or otherwise has no factual content worth asking about, reply exactly SKIP.

Reply with the question alone, or SKIP.

Passage:
{text}"""


def sample_chunks(chunks: List[Dict], count: int, min_chars: int, seed: int) -> List[Dict]:
    """Spread the sample across sources so one long paper cannot dominate."""
    by_source: Dict[str, List[Dict]] = defaultdict(list)
    for chunk in chunks:
        if len(chunk["text"]) >= min_chars:
            by_source[chunk["metadata"].get("source", "unknown")].append(chunk)

    rng = random.Random(seed)
    for group in by_source.values():
        rng.shuffle(group)

    picked: List[Dict] = []
    sources = sorted(by_source)
    while len(picked) < count and any(by_source[s] for s in sources):
        for source in sources:
            if by_source[source] and len(picked) < count:
                picked.append(by_source[source].pop())
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evaluation questions from the index")
    parser.add_argument("--count", type=int, default=45)
    parser.add_argument("--min-chars", type=int, default=600)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--store", default="faiss_store/chunks.json")
    parser.add_argument("--out", default="evaluation/generated.json")
    args = parser.parse_args()

    config = load_config()
    setup_logging(config.logging.level)

    chunks = json.loads(Path(args.store).read_text(encoding="utf-8"))
    log.info("Read %d chunks", len(chunks))

    llm = build_llm(config.llm.provider, config.llm.fast_model or config.llm.model,
                    config.llm.temperature, config.llm.max_tokens)

    questions = []
    skipped = 0
    for chunk in sample_chunks(chunks, args.count, args.min_chars, args.seed):
        question = text_of(llm.invoke(PROMPT.format(text=chunk["text"])))
        if question.upper().startswith("SKIP") or len(question) < 15:
            skipped += 1
            continue

        metadata = chunk["metadata"]
        label = {"source": metadata.get("source")}
        if metadata.get("page") is not None:
            label["page"] = metadata["page"]

        questions.append(
            {
                "id": f"gen-{len(questions) + 1:03d}",
                "question": question,
                "relevant": [label],
                "provenance": "generated",
                "note": f"Written from chunk {chunk['chunk_id']}",
            }
        )
        log.info("%2d. %s", len(questions), question[:90])

    Path(args.out).write_text(
        json.dumps(
            {
                "note": "Generated from single chunks. The label is the chunk the question "
                        "was written from, so it is correct by construction. These questions "
                        "share vocabulary with their source passage and are therefore easier "
                        "than questions asked cold.",
                "questions": questions,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n{len(questions)} questions written to {args.out}, {skipped} passages skipped")
    print(f"Review a sample, then: python -m rag.cli evaluate --dataset {args.out}")


if __name__ == "__main__":
    main()
