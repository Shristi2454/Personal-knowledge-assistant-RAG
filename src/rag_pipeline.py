"""
rag_pipeline.py
----------------
Top-level orchestration: ingest documents -> chunk -> embed -> store,
then query -> embed -> retrieve -> generate.
"""

from __future__ import annotations

from typing import List

from .chunking import Chunk, fixed_size_chunk, semantic_chunk, split_sentences
from .embeddings import Embedder, get_embedder
from .generate import Generator, get_generator
from .vector_store import VectorStore

NO_CONTEXT_MESSAGE = "No relevant context found for that question."


class PersonalKnowledgeAssistant:
    def __init__(
        self,
        embedder: str | Embedder = "tfidf",
        generator: str | Generator = "echo",
        chunk_strategy: str = "semantic",
    ):
        self.embedder = embedder if isinstance(embedder, Embedder) else get_embedder(embedder)
        self.generator = generator if isinstance(generator, Generator) else get_generator(generator)
        if chunk_strategy not in ("semantic", "fixed_size"):
            raise ValueError(
                f"Unknown chunk strategy: {chunk_strategy} (use 'semantic' or 'fixed_size')"
            )
        self.chunk_strategy = chunk_strategy
        self.store = VectorStore()
        self.store.embedder_name = self.embedder_name

    @property
    def embedder_name(self) -> str:
        return type(self.embedder).__name__

    def ingest(self, text: str, source: str = "unknown") -> int:
        """
        Chunk, embed, and add a document to the knowledge base, keeping
        everything already in it. Returns the number of chunks added.
        """
        existing = self.store.chunks

        if self.embedder.needs_fit:
            # Fit on the existing knowledge base plus the new document's
            # sentences first, so the semantic chunker can see the new
            # document's words (they may not be in the old vocabulary).
            corpus = [c.text for c in existing] + split_sentences(text)
            if not corpus:
                return 0
            self.embedder.fit(corpus)

        if self.chunk_strategy == "semantic":
            chunks: List[Chunk] = semantic_chunk(text, self.embedder)
        else:
            chunks = fixed_size_chunk(text)

        if not chunks:
            return 0

        # Number chunks across the whole knowledge base, so a chunk number
        # in an answer's citation points at exactly one chunk.
        for offset, c in enumerate(chunks):
            c.index = len(existing) + offset
            c.metadata["source"] = source

        if self.embedder.needs_fit:
            # The vocabulary changed, so every chunk has to be re-embedded
            # for old and new vectors to stay comparable. Fine at personal
            # scale; a pretrained embedder skips this and only embeds new text.
            all_chunks = existing + chunks
            self.embedder.fit([c.text for c in all_chunks])
            self.store.replace(all_chunks, self.embedder.embed([c.text for c in all_chunks]))
        else:
            self.store.add(chunks, self.embedder.embed([c.text for c in chunks]))
        return len(chunks)

    def retrieve(self, question: str, top_k: int = 4, min_score: float = 0.0):
        """Return raw (chunk, score) pairs without generation — useful for
        inspecting/debugging retrieval quality on its own."""
        if len(self.store) == 0:
            return []
        query_vector = self.embedder.embed([question])[0]
        return self.store.search(query_vector, top_k=top_k, min_score=min_score)

    def ask(self, question: str, top_k: int = 4, min_score: float = 0.0) -> str:
        chunks = [c for c, _score in self.retrieve(question, top_k=top_k, min_score=min_score)]
        if not chunks:
            # Don't spend an LLM call on an answer with no context to ground it.
            return NO_CONTEXT_MESSAGE
        return self.generator.generate(question, chunks)

    def save(self, path: str) -> None:
        self.store.embedder_name = self.embedder_name
        self.store.save(path)

    def load(self, path: str) -> None:
        """Load a saved knowledge base. Raises FileNotFoundError if there is none."""
        store = VectorStore.load(path)
        if store.embedder_name and store.embedder_name != self.embedder_name:
            raise ValueError(
                f"The knowledge base at {path} was built with {store.embedder_name}, "
                f"but the current embedder is {self.embedder_name}. Switch EMBEDDER back, "
                f"or re-ingest your documents with the new embedder."
            )
        self.store = store
        self.store.embedder_name = self.embedder_name
        if self.embedder.needs_fit and len(store):
            # Rebuild the fitted vocabulary from the stored chunks (it was
            # fitted on exactly these texts at ingest time), and re-embed so
            # the vectors are guaranteed to match it — this also upgrades a
            # store saved by an older version of this code.
            texts = [c.text for c in store.chunks]
            self.embedder.fit(texts)
            self.store.replace(store.chunks, self.embedder.embed(texts))
