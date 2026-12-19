# Personal Knowledge Assistant — Smart Chunking RAG

A small retrieval-augmented generation (RAG) pipeline built from first
principles: document ingestion, two chunking strategies (naive fixed-size
vs. semantic/"smart" chunking), pluggable embedding backends, a
from-scratch cosine-similarity vector store, and pluggable answer
generation (OpenAI, Anthropic Claude, or a fully offline echo mode).

Runs end-to-end with **zero API keys and zero network calls** by default
(TF-IDF embeddings + offline retrieval), and upgrades cleanly to real
neural embeddings and LLM-generated answers when keys are available.

## Why this project

Most RAG tutorials chunk text by a fixed character count and stop there.
That's fast, but it routinely slices a chunk mid-thought, which hurts
retrieval quality — a chunk that mixes the end of one idea and the start
of another matches neither well. This project instead implements
**semantic chunking**: it embeds each sentence, measures the similarity
between consecutive sentences, and starts a new chunk when the topic
shifts. The goal was to actually build and understand every layer of a
RAG system — chunking strategy, embedding choice, vector search, and
generation — rather than calling a single all-in-one library.

## Architecture

```
Document
   │
   ▼
[chunking.py]      fixed_size_chunk()  OR  semantic_chunk()
   │
   ▼
[embeddings.py]    TfidfEmbedder | SentenceTransformerEmbedder | OpenAIEmbedder
   │
   ▼
[vector_store.py]  from-scratch cosine-similarity search (numpy)
   │
   ▼  (at query time)
[generate.py]      EchoGenerator | OpenAIGenerator | AnthropicGenerator
   │
   ▼
Answer
```

Every stage is behind a small interface (`Embedder`, `Generator`,
`VectorStore`), so swapping, say, TF-IDF for `sentence-transformers`, or
OpenAI generation for Claude, means changing one config value — not
rewriting the pipeline.

## Design decisions worth calling out

- **The vector store is hand-built with numpy, not FAISS/Chroma.** For a
  personal-scale knowledge base, brute-force cosine similarity is fast
  enough, and building it directly makes retrieval fully transparent and
  easy to debug — you can see exactly why a chunk scored the way it did.
- **TF-IDF is the default embedder**, deliberately, so the whole pipeline
  runs offline with no API cost and no external model download. It's the
  weakest of the three backends (bag-of-words, no real semantics) — that
  trade-off is intentional and documented, not hidden.
- **Everything is pluggable**, because picking the right model for a task
  is an evidence-based, benchmarked decision, not a one-time choice — the
  same reasoning applies whether you're comparing TF-IDF vs. neural
  embeddings here, or Claude vs. ChatGPT in production.

## Setup

```bash
pip install -r requirements.txt
```

To enable real embeddings or LLM-generated answers, copy `.env.example`
to `.env`, set the backend you want, and add the relevant API key. The
project works with none of this configured — it just runs in offline
mode.

## Usage

```bash
# Run the built-in demo (ingests the sample doc, asks 3 example questions)
python cli.py demo

# Ingest your own document
python cli.py ingest path/to/your_notes.md

# Ask a question against whatever's been ingested
python cli.py ask "What does this document say about X?"

# Only use chunks above a similarity score (useful with neural embedders)
python cli.py ask "..." --min_score 0.25
```

Each `ingest` adds to the knowledge base rather than replacing it. The
knowledge base lives in `.pka_store/` next to `cli.py` (override with the
`PKA_STORE` variable); delete that folder to start over. It is built for
one embedder: if you change `EMBEDDER`, delete it and re-ingest. With
TF-IDF, every ingest refits the vocabulary and re-embeds all chunks, which
is quick at personal scale.

Settings are read from a `.env` file next to `cli.py`; real environment
variables take precedence over it.

## Tests

```bash
pytest tests/ -v
```

## Known limitations / next steps

- TF-IDF retrieval is noticeably weaker than neural embeddings on
  paraphrased questions — swapping in `sentence-transformers` (already
  wired up, just needs the package installed) is the first upgrade.
- No PDF/HTML ingestion yet — currently plain text/markdown only.
- No re-ranking step after initial retrieval.
- A natural extension of this project is wrapping it as a browser or
  editor extension so it can pull knowledge-base answers into whatever
  you're working in — currently on the roadmap, not yet built.
