from langchain_core.documents import Document

from rag.ingest.chunking import chunk_documents


def _doc(text, **metadata):
    return Document(page_content=text, metadata=metadata)


def test_metadata_survives_chunking():
    docs = [_doc("word " * 800, source="paper.pdf", page=2, file_type="pdf")]
    chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(c.metadata["source"] == "paper.pdf" for c in chunks)
    assert all(c.page == 2 for c in chunks)
    assert chunks[0].citation() == "paper.pdf, page 3"


def test_chunk_ids_are_unique_and_indexed_per_source():
    docs = [_doc("alpha " * 400, source="a.txt"), _doc("beta " * 400, source="b.txt")]
    chunks = chunk_documents(docs, chunk_size=150, chunk_overlap=0)

    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert [c.metadata["chunk_index"] for c in chunks if c.source == "a.txt"][:2] == [0, 1]


def test_empty_and_whitespace_documents_are_dropped():
    assert chunk_documents([_doc("   ", source="blank.txt")]) == []


def test_text_is_cleaned_during_chunking():
    chunks = chunk_documents([_doc("hello​world  ﬁne", source="x.txt")])
    assert chunks[0].text == "helloworld fine"
