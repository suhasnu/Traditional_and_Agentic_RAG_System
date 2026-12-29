# Traditional and Agentic RAG System

Retrieval-Augmented Generation over your own documents. The repository holds two
pipelines behind one set of modules: a traditional retrieve-then-generate
pipeline that cites its sources, and an agentic pipeline built with LangGraph
that decides per question whether retrieval is needed at all.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)
![LangGraph](https://img.shields.io/badge/LangGraph-Agent-1C3C3C)
![License](https://img.shields.io/badge/License-MIT-green)

## What it does

- Loads PDF, TXT, CSV, Excel, Word and JSON files, one bad file does not stop the run.
- Cleans the Unicode damage that PDF extraction leaves behind.
- Carries the source file and page through chunking into the index, so every answer can cite where it came from.
- Combines dense search with BM25 keyword search and fuses the two rankings, then reorders the result with a cross-encoder.
- Pulls in the neighbours of each retrieved chunk, so a sentence cut at a chunk boundary is not handed to the model half finished.
- Drops weak matches below a similarity threshold and says it cannot answer, instead of guessing.
- Swaps the vector store between FAISS and ChromaDB with one line of config.
- Runs on Claude, Groq or Gemini, also a config switch.

## How it works

```mermaid
flowchart LR
    A["Documents"] --> B["Load and clean"]
    B --> C["Chunk, 1000 chars, 200 overlap"]
    C --> D["Embed, all-MiniLM-L6-v2"]
    D --> E[("Vector store")]
    Q["Question"] --> E
    Q --> F["BM25"]
    E --> G["Rank fusion"]
    F --> G
    G --> H["Cross-encoder rerank"]
    H --> I["Neighbour expansion"]
    I --> L["LLM"]
    L --> O["Answer with citations"]
```

The agentic pipeline wraps the same retriever in a LangGraph state graph: a
routing node decides whether the question needs context, and generation either
grounds the answer in retrieved chunks or answers directly.

## Project structure

```
rag/
├── config.py          # typed config from config.yaml, overridable by env vars
├── schema.py          # Chunk, ScoredChunk, Answer
├── text_clean.py      # Unicode normalisation for PDF text
├── embeddings.py      # Embedder interface, Sentence Transformers implementation
├── llm.py             # Claude, Groq and Gemini behind one builder
├── cli.py             # build-index, ask, agent
├── ingest/            # file loaders and chunking
├── stores/            # FAISS and ChromaDB behind one protocol
├── retrieval/         # BM25, rank fusion, reranking, neighbour expansion
└── pipelines/         # traditional and agentic
data/                  # sample PDFs and text files
tests/                 # 55 tests, no model download needed
```

## Getting started

```bash
git clone https://github.com/suhasnu/Tradition_and_Agentic_RAG_System.git
cd Tradition_and_Agentic_RAG_System
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project root with your API key:

```env
ANTHROPIC_API_KEY=your_key
```

Build the index and ask a question:

```bash
python -m rag.cli build-index
python -m rag.cli ask "What is the attention mechanism?"
python -m rag.cli agent "What is the attention mechanism?"
```

Compare the retrieval settings on the same question:

```bash
python -m rag.cli ask "What is the attention mechanism?" --show-scores
python -m rag.cli ask "What is the attention mechanism?" --mode dense
python -m rag.cli ask "What is the attention mechanism?" --no-rerank
```

From Python:

```python
from rag.pipelines.traditional import TraditionalRAG

rag = TraditionalRAG.from_config()
print(rag.ask("What is the attention mechanism?"))
```

Run the tests with `pytest`.

## Design decisions

- **Normalised vectors and an inner-product index.** Scores come out as cosine
  similarity in `[-1, 1]`, so one threshold works across embedding models.
- **Exact FAISS index.** The sample corpus is small, so approximate search would
  add complexity without any speed gain.
- **Metadata in JSON, not pickle.** The index is inspectable and loading it does
  not execute arbitrary code.
- **A manifest beside the index.** Loading fails loudly if the index was built
  with a different embedding model, instead of returning nonsense scores.
- **Chunks of 1000 characters with 200 overlap.** Keeps a paragraph together and
  stops an answer being cut at a chunk boundary.
- **Rank fusion rather than weighted scores.** BM25 scores are unbounded and
  cosine similarities are not, so adding them needs a weight tuned per corpus.
  Reciprocal rank fusion uses only the ranks and needs no tuning.
- **Rerank a candidate set, do not search with the cross-encoder.** It reads the
  query and the chunk together, which is accurate but too slow for the whole
  corpus, so it reorders the top twenty.
- **The threshold is checked against a calibrated score.** The rerank logit is
  turned into a probability, so `min_score` compares against either a
  probability or a cosine similarity, never against a rank-fusion score, which
  has no absolute meaning. The cross-encoder saturates near 1 for anything
  relevant, so the reported confidence separates grounded from ungrounded
  answers rather than ranking good answers against each other.

## Roadmap

- Replace the keyword routing with an LLM relevance grader, query rewriting and a retrieval retry.
- Evaluation harness: retrieval metrics and RAGAS faithfulness, comparing the pipelines.
- FastAPI endpoint and a Streamlit chat interface.

## Tech stack

Python · LangChain · LangGraph · Sentence Transformers · FAISS · ChromaDB ·
BM25 · Claude · PyPDF · PyMuPDF

The PDFs in `data/pdf/` are publicly available research papers used as test
documents, all rights remain with their authors.

## License

[MIT](LICENSE)

## Author

**Suhas Nandihalli Umesh**, M.Sc. Data Science student at Fulda University of Applied Sciences
[LinkedIn](https://www.linkedin.com/in/suhas-nu-34840a217/) · [GitHub](https://github.com/suhasnu)
