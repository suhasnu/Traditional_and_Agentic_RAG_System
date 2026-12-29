from rag.retrieval.fusion import reciprocal_rank_fusion
from rag.schema import ScoredChunk


def test_a_chunk_ranked_by_both_retrievers_wins(chunks):
    dense = [ScoredChunk(chunks[0], 0.9, {"dense": 0.9}), ScoredChunk(chunks[1], 0.8, {"dense": 0.8})]
    keyword = [ScoredChunk(chunks[1], 5.0, {"bm25": 5.0}), ScoredChunk(chunks[2], 2.0, {"bm25": 2.0})]

    fused = reciprocal_rank_fusion([dense, keyword])
    assert fused[0].chunk.chunk_id == chunks[1].chunk_id


def test_component_scores_are_kept_for_inspection(chunks):
    dense = [ScoredChunk(chunks[0], 0.9, {"dense": 0.9})]
    keyword = [ScoredChunk(chunks[0], 5.0, {"bm25": 5.0})]

    fused = reciprocal_rank_fusion([dense, keyword])
    assert fused[0].components["dense"] == 0.9
    assert fused[0].components["bm25"] == 5.0
    assert fused[0].components["rrf"] == fused[0].score


def test_scores_depend_on_rank_not_magnitude(chunks):
    huge = [ScoredChunk(chunks[0], 9999.0, {"bm25": 9999.0})]
    small = [ScoredChunk(chunks[1], 0.01, {"dense": 0.01})]

    fused = reciprocal_rank_fusion([huge, small])
    assert fused[0].score == fused[1].score


def test_top_k_limits_the_output(chunks):
    lists = [[ScoredChunk(c, 1.0, {"dense": 1.0}) for c in chunks]]
    assert len(reciprocal_rank_fusion(lists, top_k=2)) == 2


def test_empty_input():
    assert reciprocal_rank_fusion([[]]) == []
