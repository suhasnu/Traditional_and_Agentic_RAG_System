from rag.retrieval.neighbours import expand_with_neighbours
from rag.schema import ScoredChunk


def test_split_sentence_is_stitched_back(split_chunks):
    hit = [ScoredChunk(split_chunks[0], 0.9, {"dense": 0.9})]
    expanded = expand_with_neighbours(hit, split_chunks, window=1)

    assert "weighted sum" in expanded[0].chunk.text
    assert expanded[0].chunk.text.startswith("an attention function")


def test_citation_and_score_are_unchanged(split_chunks):
    hit = [ScoredChunk(split_chunks[0], 0.9, {"dense": 0.9})]
    expanded = expand_with_neighbours(hit, split_chunks, window=1)

    assert expanded[0].chunk.citation() == "paper.pdf, page 3"
    assert expanded[0].score == 0.9


def test_neighbours_never_cross_a_source_boundary(split_chunks):
    hit = [ScoredChunk(split_chunks[2], 0.5, {"dense": 0.5})]
    expanded = expand_with_neighbours(hit, split_chunks, window=1)

    assert expanded[0].chunk.text == "unrelated text about gardening"


def test_window_zero_is_a_no_op(split_chunks):
    hit = [ScoredChunk(split_chunks[0], 0.9, {"dense": 0.9})]
    assert expand_with_neighbours(hit, split_chunks, window=0)[0].chunk.text == split_chunks[0].text
