"""
rag_pipeline.py
----------------
Top-level orchestration: ingest documents -> chunk -> embed -> store,
then query -> embed -> retrieve -> generate.
"""

from __future__ import annotations

from typing import List

from .chunking import Chunk, fixed_size_chunk, semantic_chunk
from .embeddings import Embedder, get_embedder
from .generate import Generator, get_generator
from .vector_store import VectorStore


class PersonalKnowledgeAssistant:
    def __init__(
        self,
        embedder: str | Embedder = "tfidf",
        generator: str | Generator = "echo",
        chunk_strategy: str = "semantic",
    ):
        self.embedder = embedder if isinstance(embedder, Embedder) else get_embedder(embedder)
        self.generator = generator if isinstance(generator, Generator) else get_generator(generator)
        self.chunk_strategy = chunk_strategy
        self.store = VectorStore()

    def ingest(self, text: str, source: str = "unknown") -> int:
        """Chunk, embed, and index a document. Returns number of chunks added."""
        if self.chunk_strategy == "semantic":
            chunks: List[Chunk] = semantic_chunk(text, self.embedder)
        else:
            chunks = fixed_size_chunk(text)

        for c in chunks:
            c.metadata["source"] = source

        if not chunks:
            return 0

        vectors = self.embedder.embed([c.text for c in chunks])
        self.store.add(chunks, vectors)
        return len(chunks)

    def ask(self, question: str, top_k: int = 4) -> str:
        query_vector = self.embedder.embed([question])[0]
        results = self.store.search(query_vector, top_k=top_k)
        chunks = [c for c, _score in results]
        return self.generator.generate(question, chunks)

    def retrieve(self, question: str, top_k: int = 4):
        """Return raw (chunk, score) pairs without generation — useful for
        inspecting/debugging retrieval quality on its own."""
        query_vector = self.embedder.embed([question])[0]
        return self.store.search(query_vector, top_k=top_k)
