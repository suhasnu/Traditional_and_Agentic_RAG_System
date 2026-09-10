# Traditional and Agentic RAG System

Retrieval-Augmented Generation (RAG) lets a language model answer questions from your own documents instead of relying only on what it memorised during training. This repository builds RAG step by step: a traditional retrieve-then-generate pipeline on three different vector stores (FAISS, ChromaDB and Typesense Cloud), an enhanced pipeline that cites its sources, and an agentic version built with LangGraph that decides for each question whether retrieval is needed at all.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)
![LangGraph](https://img.shields.io/badge/LangGraph-Agent-1C3C3C)
![License](https://img.shields.io/badge/License-MIT-green)

## Highlights

- **Multi-format ingestion.** Loads PDF, TXT, CSV, Excel, Word and JSON files through LangChain loaders, with per-file error handling so one broken file does not stop the run.
- **Text cleaning for messy PDFs.** Normalises Unicode (NFKC) and strips control, zero-width and surrogate characters left behind by PDF parsing, which otherwise break the embedding step.
- **Three vector stores.** FAISS for exact local search persisted to disk, ChromaDB as a persistent collection with page-level metadata, and Typesense Cloud as a hosted search engine.
- **Answers you can check.** The enhanced pipeline filters weak matches with a similarity threshold and returns the answer with source citations (file and page), a confidence score, an optional two-sentence summary and a query history.
- **Agentic RAG.** A LangGraph state graph routes each question: it retrieves context only when the question needs it, then generates the answer.
- **Fast inference.** Uses Groq-hosted Llama models (`llama-3.1-8b-instant` for the pipelines, `llama-3.3-70b-versatile` for the agent).

## How it works

### Traditional RAG pipeline

```mermaid
flowchart LR
    A["Documents<br/>PDF, TXT, CSV, Excel, Word, JSON"] --> B["Load and clean text"]
    B --> C["Chunk<br/>1000 chars, 200 overlap"]
    C --> D["Embed<br/>all-MiniLM-L6-v2, 384 dims"]
    D --> E[("Vector store<br/>FAISS / ChromaDB / Typesense")]
    Q["User question"] --> QE["Embed question"]
    QE --> E
    E --> K["Top-k chunks"]
    K --> L["Groq LLM"]
    L --> O["Answer with sources"]
```

### Agentic RAG with LangGraph

```mermaid
flowchart LR
    Q["Question"] --> D{"Needs retrieval?"}
    D -- yes --> R["Retrieve top-k chunks<br/>from FAISS"]
    D -- no --> G["Generate answer"]
    R --> G
    G --> A["Answer"]
```

The graph holds a typed state (question, retrieved documents, answer, retrieval decision). The `decide` node sets the route, a conditional edge sends the question either to `retrieve` or straight to `generate`, and `generate` builds a context-grounded prompt when documents were retrieved or answers directly when they were not.

## What is inside

| Component | Location | What it does |
| --- | --- | --- |
| Document basics | `notebook/document.ipynb` | LangChain `Document` structure, text and directory loaders, PDF loading with PyMuPDF |
| Traditional RAG on ChromaDB | `notebook/pdf_loader.ipynb` | Full pipeline: PDF ingestion, chunking, embeddings, persistent ChromaDB, retriever with score threshold, Groq answers, enhanced pipeline with citations, confidence, summary and history |
| Modular pipeline on FAISS | `src/` | The notebook logic refactored into reusable Python modules (see below) |
| Typesense Cloud | `typesense.ipynb` | Keyword search over 9,979 book records with filters, facets and typo tolerance, then a LangChain Typesense vector store for RAG over an AI and ML guide |
| Agentic RAG | `agentic_rag/agentic_rag_langGraph.ipynb` | LangGraph state graph with conditional retrieval |

### Modular pipeline (`src/`)

| Module | Responsibility |
| --- | --- |
| `data_loader.py` | `load_all_documents()` loads every supported file type under a directory |
| `embeddings.py` | `EmbeddingPipeline` chunks documents and batch-encodes them with Sentence Transformers |
| `vectorstore.py` | `FaissVectorStore` builds, saves, loads and queries a FAISS index with chunk metadata |
| `search.py` | `RAGSearch` loads the index (or builds it on first run), retrieves the top-k chunks and asks the Groq LLM to answer from them |

## Project structure

```
.
├── agentic_rag/
│   └── agentic_rag_langGraph.ipynb   # Agentic RAG with LangGraph
├── data/
│   ├── pdf/                          # Sample research papers
│   ├── text_files/                   # Sample text documents
│   └── vector_store/                 # Persisted ChromaDB collection
├── faiss_store/                      # Persisted FAISS index and chunk metadata
├── notebook/
│   ├── document.ipynb                # Document loading basics
│   └── pdf_loader.ipynb              # Traditional and enhanced RAG on ChromaDB
├── src/
│   ├── data_loader.py
│   ├── embeddings.py
│   ├── vectorstore.py
│   └── search.py
├── typesense.ipynb                   # Typesense Cloud search and RAG
├── books.jsonl                       # Book records for the Typesense demo
├── ML.txt                            # AI and ML guide used as a RAG corpus
├── test.py                           # Embedding model smoke test
└── requirements.txt
```

## Getting started

### 1. Install

```bash
git clone https://github.com/suhasnu/Tradition_and_Agentic_RAG_System.git
cd Tradition_and_Agentic_RAG_System
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Optional extras: `pip install jupyter` to run the notebooks, `pip install scikit-learn` for the ChromaDB notebook, and `pip install unstructured openpyxl docx2txt` if you want to load Excel or Word files.

### 2. Configure

Create a `.env` file in the project root (it is already git-ignored):

```env
GROQ_API_KEY=your_groq_api_key
TYPESENSE_HOST=your-cluster.a1.typesense.net
TYPESENSE_API_KEY=your_typesense_api_key
```

A free Groq key is available at [console.groq.com](https://console.groq.com). The Typesense values are only needed for `typesense.ipynb`.

### 3. Run

Check that the embedding model loads:

```bash
python test.py
```

Ask a question with the modular pipeline (run from the project root). It loads the FAISS index from `faiss_store/`, or builds it from `data/` on the first run:

```bash
python -m src.search
```

Or use it from Python:

```python
from src.search import RAGSearch

rag = RAGSearch()
print(rag.search_and_summarize("What is the attention mechanism?", top_k=3))
```

To rebuild the index after adding your own files to `data/`, delete `faiss_store/` and run the command again.

## Design decisions

- **Chunks of 1000 characters with 200 overlap.** Large enough to keep a paragraph of context together, and the overlap stops an answer from being cut in half at a chunk boundary.
- **`all-MiniLM-L6-v2` embeddings.** Small, fast on a CPU and produces 384-dimensional vectors, which suits a local prototype.
- **Exact FAISS index (`IndexFlatL2`).** The sample corpus is 166 chunks, so exact search is instant and approximate indexes would add complexity without any speed gain.
- **Similarity threshold before generation.** When no chunk is relevant enough, the pipeline says so instead of letting the model guess from weak context.
- **Conditional retrieval in the agent.** Skipping retrieval for questions that do not need it saves a search and keeps unrelated context out of the prompt.

## Roadmap

- Replace the keyword-based routing with an LLM relevance grader, and let the agent rewrite the query and retrieve again when the first results are weak.
- Evaluate retrieval and answer quality with RAGAS (faithfulness, context precision).
- Carry source file and page metadata into the FAISS store so the modular pipeline can cite sources too.
- Put all three vector stores behind one retriever interface so the backend becomes a configuration choice.
- Serve the pipeline through a FastAPI endpoint with a Streamlit chat interface.

## Tech stack

Python · LangChain · LangGraph · Sentence Transformers · FAISS · ChromaDB · Typesense · Groq (Llama 3) · PyPDF · PyMuPDF · python-dotenv

## Sample data

The PDFs in `data/pdf/` are publicly available research papers used only as test documents; all rights remain with their authors.

## License

Released under the [MIT License](LICENSE).

## Author

**Suhas Nandihalli Umesh**, M.Sc. Data Science student at Fulda University of Applied Sciences
[LinkedIn](https://www.linkedin.com/in/suhas-nu-34840a217/) · [GitHub](https://github.com/suhasnu)