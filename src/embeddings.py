"""
embeddings.py
-------------
Pluggable embedding backends behind one interface, so the rest of the
pipeline (chunking, vector store) never needs to know which one is in use.
This mirrors the kind of "benchmark and pick the right model for the job"
decision a real deployment requires.

Backends:
- TfidfEmbedder            : zero external dependencies, zero API cost,
                              works fully offline. Weakest semantic quality
                              (bag-of-words), good default / CI fallback.
- SentenceTransformerEmbedder : local neural embeddings (e.g. all-MiniLM-L6-v2).
                              Much better semantic quality than TF-IDF, still
                              runs fully offline once the model is cached.
                              Requires `pip install sentence-transformers`.
- OpenAIEmbedder            : text-embedding-3-small via the OpenAI API.
                              Best quality, costs money, needs OPENAI_API_KEY.

Pick a backend with `get_embedder(name)`.
"""

from __future__ import annotations

import os
from typing import List

import numpy as np


class Embedder:
    # True for backends whose vectors depend on a vocabulary fitted to the
    # corpus (TF-IDF). The pipeline refits such backends over the whole
    # knowledge base whenever it changes, and re-embeds every chunk.
    needs_fit: bool = False

    def embed(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError

    def fit(self, texts: List[str]) -> None:
        """Fit corpus-dependent state. No-op for pretrained backends."""
        pass


class TfidfEmbedder(Embedder):
    """
    Offline, dependency-light embedder using scikit-learn's TF-IDF.

    TF-IDF vectors are only comparable if they come from the same fitted
    vocabulary: refitting per call (an easy early mistake) silently
    produces vectors of different sizes for documents vs. queries, which
    breaks cosine similarity entirely. So the vocabulary is fitted once by
    `fit()` and reused by every `embed()` call, query embeddings included.

    The pipeline calls `fit()` with the whole knowledge base each time a
    document is added, so words from later documents are in the vocabulary
    too. Nothing is persisted: the fitted state is rebuilt from the stored
    chunk texts on load, which gives the same vocabulary back.
    """

    needs_fit = True

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(stop_words="english")
        self._fitted = False

    def fit(self, texts: List[str]) -> None:
        self.vectorizer.fit(texts)
        self._fitted = True

    def embed(self, texts: List[str]) -> np.ndarray:
        if not self._fitted:
            # Used standalone (e.g. semantic_chunk in tests): fit on first use.
            self.fit(texts)
        return self.vectorizer.transform(texts).toarray()


class SentenceTransformerEmbedder(Embedder):
    """Local neural embeddings. Requires sentence-transformers + a model download."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]) -> np.ndarray:
        return np.array(self.model.encode(texts, show_progress_bar=False))


class OpenAIEmbedder(Embedder):
    """OpenAI text-embedding-3-small. Requires OPENAI_API_KEY."""

    def __init__(self, model: str = "text-embedding-3-small"):
        from openai import OpenAI

        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.model = model

    def embed(self, texts: List[str]) -> np.ndarray:
        response = self.client.embeddings.create(model=self.model, input=texts)
        return np.array([d.embedding for d in response.data])


def get_embedder(name: str = "tfidf") -> Embedder:
    name = name.lower()
    if name == "tfidf":
        return TfidfEmbedder()
    if name in ("sentence-transformers", "st", "local"):
        return SentenceTransformerEmbedder()
    if name == "openai":
        return OpenAIEmbedder()
    raise ValueError(f"Unknown embedder backend: {name}")
