import json

import pytest

from rag.config import load_config
from rag.evaluation.dataset import QAExample, Relevant, load_dataset
from rag.evaluation.judge import parse_score
from rag.evaluation.metrics import hit_rate, mean, ndcg, precision, recall, reciprocal_rank, relevance_flags
from rag.evaluation.runner import apply_overrides, evaluate_retrieval, format_table
from rag.schema import Chunk, ScoredChunk
from rag.stores.faiss_store import FaissVectorStore


def _scored(source, page=None, index=0):
    return ScoredChunk(Chunk(f"{source}#{index}", "text", {"source": source, "page": page}), 0.5)


def test_relevant_matches_source_and_page():
    label = Relevant("paper.pdf", 6)
    assert label.matches(_scored("paper.pdf", 6).chunk)
    assert not label.matches(_scored("other.pdf", 6).chunk)
    assert not label.matches(_scored("paper.pdf", 9).chunk)


def test_page_tolerance_allows_a_fact_across_a_page_break():
    label = Relevant("paper.pdf", 6)
    assert label.matches(_scored("paper.pdf", 7).chunk, page_tolerance=1)
    assert not label.matches(_scored("paper.pdf", 7).chunk, page_tolerance=0)


def test_label_without_a_page_matches_any_page_of_that_source():
    assert Relevant("notes.txt").matches(_scored("notes.txt", 3).chunk)


def test_hit_rate_and_reciprocal_rank():
    assert hit_rate([0, 0, 1]) == 1.0
    assert hit_rate([0, 0, 0]) == 0.0
    assert reciprocal_rank([0, 1, 0]) == 0.5
    assert reciprocal_rank([0, 0, 0]) == 0.0


def test_precision_and_recall():
    results = [_scored("a.pdf", 1), _scored("b.pdf", 1)]
    labels = [Relevant("a.pdf", 1), Relevant("c.pdf", 1)]

    assert precision(relevance_flags(results, labels)) == 0.5
    assert recall(results, labels) == 0.5


def test_recall_counts_each_label_once_even_with_neighbouring_chunks():
    results = [_scored("a.pdf", 1, 0), _scored("a.pdf", 2, 1)]
    assert recall(results, [Relevant("a.pdf", 1)]) == 1.0


def test_ndcg_rewards_a_relevant_result_near_the_top():
    assert ndcg([1, 0, 0], 1) > ndcg([0, 0, 1], 1)
    assert ndcg([1], 1) == pytest.approx(1.0)
    assert ndcg([0, 0], 1) == 0.0


def test_judge_score_is_normalised_to_a_fraction():
    assert parse_score("8") == 0.8
    assert parse_score("The answer scores 10 out of 10") == 1.0
    assert parse_score("no number here") == 0.0


def test_apply_overrides_leaves_the_original_config_untouched():
    base = load_config()
    changed = apply_overrides(base, {"retrieval.mode": "dense", "rerank.enabled": False})

    assert changed.retrieval.mode == "dense"
    assert changed.rerank.enabled is False
    assert base.retrieval.mode == "hybrid"


def test_dataset_round_trip(tmp_path):
    path = tmp_path / "questions.json"
    path.write_text(json.dumps({"questions": [
        {"id": "q1", "question": "What?", "relevant": [{"source": "a.pdf", "page": 2}]},
        {"id": "q2", "question": "Nothing here", "unanswerable": True},
    ]}), encoding="utf-8")

    examples = load_dataset(path)
    assert examples[0].relevant[0].page == 2
    assert examples[1].unanswerable


def test_missing_dataset_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "absent.json")


def test_retrieval_evaluation_scores_a_store(tmp_path, embedder, chunks):
    store = FaissVectorStore(tmp_path / "store", embedder)
    store.build(chunks)

    config = load_config()
    config.retrieval.mode = "dense"
    config.retrieval.top_k = 3
    config.retrieval.min_score = 0.0

    examples = [
        QAExample("q1", "machine learning is a field of study", [Relevant("notes.txt")]),
        QAExample("q2", "completely unrelated", unanswerable=True),
    ]
    result = evaluate_retrieval(examples, config, store)

    assert result.metrics["hit_rate@3"] == 1.0
    assert result.metrics["mrr"] == 1.0
    # Retrieval alone can only report that nothing cleared the threshold.
    assert "empty_on_unanswerable" in result.metrics
    assert "refusal_accuracy" not in result.metrics


def test_table_lists_every_metric_column():
    from rag.evaluation.runner import SetupResult

    table = format_table([
        SetupResult("dense", {"hit_rate@5": 0.5, "mrr": 0.25}),
        SetupResult("hybrid", {"hit_rate@5": 0.75, "mrr": 0.5}),
    ])
    assert "| setup | hit_rate@5 | mrr |" in table
    assert "0.750" in table


def test_table_marks_metrics_a_setup_did_not_measure():
    from rag.evaluation.runner import SetupResult

    table = format_table([
        SetupResult("dense", {"hit_rate@5": 0.5}),
        SetupResult("agentic", {"faithfulness": 0.9}),
    ])
    assert "nan" not in table
    assert "| dense | 0.500 | - |" in table


def test_the_shipped_question_set_is_valid():
    examples = load_dataset()
    assert len(examples) >= 10
    assert any(e.unanswerable for e in examples)
    assert all(e.relevant or e.unanswerable for e in examples)
    assert len({e.id for e in examples}) == len(examples)


def test_mean_of_nothing_is_zero():
    assert mean([]) == 0.0


def test_ndcg_never_exceeds_one_when_several_chunks_match_one_label():
    # Two neighbouring chunks of the same page both match a single label.
    assert ndcg([1, 1, 0, 0, 0], 1) <= 1.0
    assert ndcg([1, 1, 0, 0, 0], 1) == pytest.approx(1.0)


def test_ndcg_penalises_relevant_results_further_down():
    assert ndcg([0, 1, 1, 0, 0], 1) < ndcg([1, 1, 0, 0, 0], 1)


def test_provenance_defaults_to_hand_and_round_trips(tmp_path):
    path = tmp_path / "q.json"
    path.write_text(json.dumps({"questions": [
        {"id": "a", "question": "?", "relevant": [{"source": "x.pdf"}]},
        {"id": "b", "question": "?", "relevant": [{"source": "x.pdf"}], "provenance": "generated"},
    ]}), encoding="utf-8")

    examples = load_dataset(path)
    assert examples[0].provenance == "hand"
    assert examples[1].provenance == "generated"


def test_judge_reads_a_refusal():
    from rag.evaluation.judge import LLMJudge

    class Reply:
        def __init__(self, text):
            self.content = text

    class FixedLLM:
        def __init__(self, text):
            self.text = text

        def invoke(self, prompt):
            return Reply(self.text)

    assert LLMJudge(FixedLLM("YES")).refuses("I cannot answer from these documents.")
    assert not LLMJudge(FixedLLM("NO")).refuses("Hallo is hello in German.")


def test_generated_question_sampling_spreads_across_sources():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from generate_questions import sample_chunks

    chunks = (
        [{"text": "x" * 700, "metadata": {"source": "big.pdf"}, "chunk_id": f"big#{i}"} for i in range(50)]
        + [{"text": "y" * 700, "metadata": {"source": "small.txt"}, "chunk_id": "small#0"}]
    )
    picked = sample_chunks(chunks, count=6, min_chars=600, seed=1)
    sources = {c["metadata"]["source"] for c in picked}

    assert "small.txt" in sources
    assert len(picked) == 6


def test_short_chunks_are_not_sampled():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from generate_questions import sample_chunks

    chunks = [{"text": "too short", "metadata": {"source": "a.pdf"}, "chunk_id": "a#0"}]
    assert sample_chunks(chunks, count=3, min_chars=600, seed=1) == []


def test_several_question_files_merge(tmp_path):
    from rag.evaluation.dataset import load_datasets

    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps({"questions": [{"id": "x", "question": "?", "relevant": [{"source": "s"}]}]}), encoding="utf-8")
    b.write_text(json.dumps({"questions": [
        {"id": "x", "question": "duplicate", "relevant": [{"source": "s"}]},
        {"id": "y", "question": "?", "relevant": [{"source": "s"}], "provenance": "generated"},
    ]}), encoding="utf-8")

    merged = load_datasets([a, b])
    assert [e.id for e in merged] == ["x", "y"]
    assert merged[0].question == "?"


def test_the_shipped_generated_set_is_valid():
    from pathlib import Path

    path = Path("evaluation/generated.json")
    if not path.exists():
        pytest.skip("generated question set not built in this checkout")

    examples = load_dataset(path)
    assert all(e.provenance == "generated" for e in examples)
    assert all(e.relevant for e in examples)
