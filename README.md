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
- Grades every retrieved passage, rewrites the query and searches again when too few are relevant, then checks the finished answer against the passages it used.
- Measures itself against a hand-labelled question set, so a change to retrieval can be shown to help rather than assumed to.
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

The agentic pipeline wraps the same retriever in a LangGraph state graph that
corrects itself:

```mermaid
flowchart LR
    Q["Question"] --> R{"Route"}
    R -- no source needed --> G["Generate"]
    R -- cannot be in the documents --> X["Decline"]
    R -- search the documents --> S["Retrieve"]
    S --> D{"Grade each passage"}
    D -- too few relevant --> W["Rewrite query"]
    W --> S
    D -- enough --> G
    G --> C{"Supported by context?"}
    C --> A["Answer"]
```

Routing has three outcomes, not two. A question needing live data, today's
weather or a current price, is declined rather than answered from the model's
own knowledge, because a document collection cannot hold it. A question that
needs no source at all, a translation or a greeting, is answered directly and
labelled as not coming from the documents, so a citation-free answer is never
mistaken for a grounded one.

The routing, grading, rewriting and checking run on the cheap model, the answer
on the main one. The retry loop is bounded by `agent.max_attempts`, and a
failed groundedness check adds a warning to the answer rather than hiding it.

### Two kinds of agent

The graph pipeline above decides *for* the model: retrieve, grade, rewrite if
needed, generate, check. A second pipeline hands the model three tools and lets
it decide for itself:

| tool | what it does |
| --- | --- |
| `search_documents(query, top_k)` | numbered passages with source and page |
| `list_sources()` | every document in the collection |
| `read_page(source, page)` | the full text of one page, when a passage is cut off |

It runs a loop: the model calls tools, the results go back into the
conversation, and it stops when it answers. A step budget guards against a
model that keeps searching, and a failed call is reported back to the model
rather than ending the run, so it can correct a bad argument the way a person
would.

```bash
python -m rag.cli agent "What is the attention mechanism?" --style tools --show-trace
```

The graph is predictable and cheap: a fixed number of calls, and every decision
inspectable. The tool loop is flexible and not predictable: it can look
something up, notice the passage is truncated and read the whole page, which
the graph cannot do. Which is better is a question for the evaluation harness,
not for an opinion.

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
├── tools/             # the tools the tool-calling agent can call
├── observability/     # token and cost accounting per run
├── pipelines/         # traditional, agentic graph, tool-calling agent
└── evaluation/        # question set, retrieval metrics, LLM judge
evaluation/            # the labelled questions and saved reports
data/                  # sample PDFs and text files
tests/                 # 132 tests, no model download needed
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
python -m rag.cli agent "What is the attention mechanism?" --show-trace
```

From Python:

```python
from rag.pipelines.traditional import TraditionalRAG

rag = TraditionalRAG.from_config()
print(rag.ask("What is the attention mechanism?"))
```

Measure the retrieval settings against the labelled question set. This costs
nothing, no API calls are made:

```bash
python -m rag.cli evaluate
```

It reports hit rate, recall, MRR, nDCG and precision for dense, hybrid and
hybrid with reranking, plus refusal accuracy on the questions the corpus cannot
answer. Add `--answers` to also score faithfulness and answer relevance with an
LLM judge, and `--save` to write a report to `evaluation/results/`.

Every pipeline reports what it spent:

```bash
python -m rag.cli agent "What is the attention mechanism?" --style tools --show-cost
```

Evaluation runs report calls, tokens and dollars per question alongside the
quality metrics, so "the tool agent is more accurate" can be weighed against
what it costs. Use `--limit` to try a run cheaply before paying for all of it.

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
- **A judge prompt instead of RAGAS.** RAGAS covers the same two answer
  metrics, but it pulls in a large dependency tree and pins its own LLM
  clients. Two prompts against the configured provider keep the install small
  and the scores comparable across providers.
- **Cost is measured, not estimated.** Each pipeline wraps its model in a
  tracker that records tokens in and out per call and prices them from
  `config.yaml`. Structured calls use `include_raw` so the token counts survive
  the parse, which they would not if only the parsed object came back.
- **The cheap model does the judging.** Routing, grading, rewriting and the
  groundedness check run several times per question, so they use
  `llm.fast_model`. Only the answer itself uses the main model.
- **A failed grade rewrites the query rather than giving up.** The first
  phrasing of a question often does not match the words a document uses, and
  one rewrite is usually enough to find the passage.
- **Decisions arrive as schemas, not as text to parse.** Routing, grading,
  rewriting and the groundedness check are bound to Pydantic models, so the
  provider enforces the shape through its tool calling rather than the agent
  guessing at "Passages 1, 3 and 4 look useful". Providers that cannot enforce
  a schema, and transient failures from those that can, fall back to the text
  prompt and its parser, which is the behaviour the agent had before and is
  still covered by tests rather than being an untested branch.
- **An unparseable grader reply keeps every passage.** On that fallback path,
  losing recall to a malformed response is worse than carrying one weak passage
  into the prompt.
- **Rerank a candidate set, do not search with the cross-encoder.** It reads the
  query and the chunk together, which is accurate but too slow for the whole
  corpus, so it reorders the top twenty.
- **The threshold is checked against a calibrated score.** The rerank logit is
  turned into a probability, so `min_score` compares against either a
  probability or a cosine similarity, never against a rank-fusion score, which
  has no absolute meaning. The cross-encoder saturates near 1 for anything
  relevant, so the reported confidence separates grounded from ungrounded
  answers rather than ranking good answers against each other.

## Evaluation

`evaluation/questions.json` holds questions labelled by hand against the
documents in `data/`, including three the corpus cannot answer, which score
whether the pipeline correctly refuses. A retrieved chunk counts as relevant if
it comes from the labelled source within one page, because a fact can straddle
a page break.

Retrieval metrics need no LLM, so they are cheap enough to run on every change.
Answer metrics use a judge model: faithfulness, whether the answer follows from
its context, and relevance, whether it addresses the question.

### Results

The corpus is 36 arXiv papers plus the sample text files, 3,135 chunks, built
by `scripts/fetch_corpus.py`.

All 55 questions, 52 of them answerable:

| setup | hit_rate@5 | recall@5 | mrr | ndcg@5 | precision@5 |
| --- | --- | --- | --- | --- | --- |
| dense | 0.904 | 0.904 | 0.851 | 0.830 | 0.451 |
| hybrid | 0.942 | 0.942 | 0.875 | 0.863 | 0.500 |
| hybrid + rerank | 0.962 | 0.952 | 0.901 | 0.885 | 0.465 |

The 17 hand-written questions alone, which are harder:

| setup | hit_rate@5 | recall@5 | mrr | ndcg@5 | precision@5 |
| --- | --- | --- | --- | --- | --- |
| dense | 0.643 | 0.643 | 0.607 | 0.607 | 0.332 |
| hybrid | 0.786 | 0.786 | 0.607 | 0.643 | 0.371 |
| hybrid + rerank | 0.857 | 0.821 | 0.679 | 0.691 | 0.382 |

Both are reported because the generated questions are easier by construction:
each was written from a passage and borrows its vocabulary, so retrieval has
more to match on than a question asked cold. The ordering is the same in both,
and that consistency across every metric is the real result. The gaps are
small: with 52 answerable questions one question is worth 1.9 points, so dense
to hybrid is two questions and hybrid to rerank is one.

The hand-written set shows one effect the generated set hides. Three of its
questions name the paper they ask about, because thirty transformer papers make
"which optimizer did the Transformer authors use" ambiguous. Those extra words
dilute the question embedding and dense retrieval got worse, while BM25 matches
the title exactly and recovers them. Verbose, specific questions are where a
keyword retriever earns its place.

### Why the corpus size changed the answer

The same evaluation on the original 5 documents, 209 chunks, gave the opposite
verdict:

| setup | hit_rate@5 | mrr | ndcg@5 | precision@5 | refusal accuracy |
| --- | --- | --- | --- | --- | --- |
| dense | 1.000 | 0.871 | 0.894 | 0.589 | 1.000 |
| hybrid | 1.000 | 0.899 | 0.916 | 0.646 | 1.000 |
| hybrid + rerank | 0.857 | 0.750 | 0.778 | 0.567 | 1.000 |

Reranking lost on every metric there and wins on every metric here. Nothing in
the code changed. A cross-encoder exists to separate candidates that look alike,
and with five documents there were none to separate, so it only had room to make
mistakes. The lesson is about the benchmark rather than the model: a corpus
small enough for dense retrieval to score a perfect hit rate cannot tell you
anything about retrieval.

### Answer quality across the three pipelines

| pipeline | faithfulness | answer relevance | refusal accuracy |
| --- | --- | --- | --- |
| traditional | 0.946 | 0.913 | 0.333 |
| agentic graph | 0.937 | 0.912 | 1.000 |
| tool calling | 0.921 | 0.942 | 0.667 |

No pipeline wins. Each is best at one thing and worst at another, which is the
useful result.

The traditional pipeline is the most faithful. It receives five passages and
answers from them, with little room to stray. The tool agent is the least
faithful and the most relevant at the same time: it searches several times,
gathers ten or more passages and writes synthesising claims such as "four
papers are mainly about knowledge distillation", which no single passage
states. More context and more synthesis means better answers and more room for
a claim that does not follow from any one passage.

The graph pipeline refuses every unanswerable question because its grader is an
explicit filter. The tool agent has only an instruction in its system prompt,
and follows it less reliably.

Refusal accuracy rests on three questions, so the difference between 0.333 and
1.000 is two questions. Treat it as a direction, not a measurement, until the
unanswerable set is larger.

### Why the corpus size changed the answer

The same evaluation on the original 5 documents, 209 chunks, gave the opposite
verdict:

| setup | hit_rate@5 | mrr | ndcg@5 | precision@5 | refusal accuracy |
| --- | --- | --- | --- | --- | --- |
| dense | 1.000 | 0.871 | 0.894 | 0.589 | 1.000 |
| hybrid | 1.000 | 0.899 | 0.916 | 0.646 | 1.000 |
| hybrid + rerank | 0.857 | 0.750 | 0.778 | 0.567 | 1.000 |

Reranking lost on every metric there and wins on every metric here. Nothing in
the code changed. A cross-encoder exists to separate candidates that look alike,
and with five documents there were none to separate, so it only had room to make
mistakes. The lesson is about the benchmark rather than the model: a corpus
small enough for dense retrieval to score a perfect hit rate cannot tell you
anything about retrieval.

### Answer quality, traditional against agentic

| pipeline | faithfulness | answer relevance | refusal accuracy |
| --- | --- | --- | --- |
| traditional | 0.943 | 0.886 | 0.333 |
| agentic | 0.950 | 0.936 | 0.667 |

The agent is ahead on all three. It refuses two of the three unanswerable
questions against the traditional pipeline's one, because the grader rejects
passages that are merely on topic, and a similarity threshold cannot do that:
at this corpus size something is always on the topic. A question about next
week's weather matches a momentum-transformer paper on time series, and one
about cost per token matches papers on model efficiency.

Refusal accuracy is measured by asking a judge whether the response actually
declines, rather than by checking that it cited no source. Those are not the
same thing: a question routed away from the documents cites nothing and is
still an answer. An earlier version of this metric used the weaker test and
reported 1.000 for the agent, which was wrong.

The question set has 14 answerable questions, so one question is worth about
seven points of hit rate, and the gap between dense and hybrid is small enough
to be noise. Two of the questions are also now under-specified: asking which
optimizer "the Transformer authors" used is ambiguous when thirty papers in the
corpus discuss transformers.

## Roadmap

- Grow the unanswerable set past three questions, so refusal accuracy is a measurement rather than a direction.
- Break multi-part questions into sub-questions and retrieve for each.
- Score the agents on their path, not just their answer: tool choice, repeated queries, steps to an answer.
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
