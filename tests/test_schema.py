from rag.schema import Chunk


def test_citation_includes_one_based_page():
    chunk = Chunk("a#0", "text", {"source": "paper.pdf", "page": 4})
    assert chunk.citation() == "paper.pdf, page 5"


def test_citation_without_page():
    assert Chunk("a#0", "text", {"source": "notes.txt"}).citation() == "notes.txt"


def test_unknown_source():
    assert Chunk("a#0", "text").citation() == "unknown"
