"""Prompts for the agent's decision nodes, kept apart from the graph."""

ROUTE = """Decide whether to search the user's document collection before answering.

The collection contains:
{corpus}

Answer RETRIEVE for any question about facts, definitions, methods, results or
details, even when you already know the answer yourself. The documents are the
authority here, not your own knowledge, and an answer drawn from them can be
checked against a source.

Answer DIRECT only when no source is needed at all: greetings and small talk,
translating or rewriting text the user supplied, arithmetic, or questions about
this conversation.

Answer DECLINE when the question needs information this collection cannot
contain and no document could settle: live or current data such as today's
weather, prices or news, private information, or anything about events after the
documents were written.

Reply with one word, RETRIEVE, DIRECT or DECLINE.

Question: {question}"""

GRADE = """You are filtering search results. Below are numbered passages retrieved
for a question. Decide which ones contain information that helps answer it.

Be strict: a passage that merely shares vocabulary with the question, or that
discusses a different subject using similar words, is not relevant.

Reply with the numbers of the useful passages separated by commas, for example
1,3,4. Reply NONE if no passage is useful. Reply with nothing else.

Question: {question}

Passages:
{context}"""

REWRITE = """The search for this question returned too little that was relevant.
Rewrite it as a better search query.

Use the specific terms a document would use rather than conversational phrasing,
keep the meaning unchanged, and do not add facts that are not in the question.

Reply with the rewritten query and nothing else.

Original question: {question}
Previous query: {query}"""

GROUNDED_CHECK = """Check whether an answer is supported by the context it was written from.

Reply SUPPORTED if every factual claim in the answer follows from the context.
Reply UNSUPPORTED if any claim does not. A statement that the context lacks
certain information is itself supported.

Reply with one word.

Context:
{context}

Answer:
{answer}"""

GROUNDED_ANSWER = """Answer the question using only the context below.
Each context block is numbered. Cite the blocks you used as [1], [2] and so on.
If the context does not contain the answer, say so.

Context:
{context}

Question: {question}

Answer:"""

DIRECT_ANSWER = "Answer the following question: {question}"
