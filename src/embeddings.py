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
    def embed(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError

    def save(self, path: str) -> None:
        """Persist any fitted state. No-op for stateless backends."""
        pass

    def load(self, path: str) -> None:
        """Restore fitted state saved by save(). No-op for stateless backends."""
        pass


class TfidfEmbedder(Embedder):
    """
    Offline, dependency-light embedder using scikit-learn's TF-IDF.

    Fits its vocabulary ONCE, on the first batch of text it ever sees
    (typically the sentences of the first ingested document), then reuses
    that fixed vocabulary for every later call — including chunk-level
    embeddings and query embeddings. This is important: TF-IDF vectors are
    only comparable to each other if they were produced from the same
    vocabulary/dimensionality. Refitting per call (an easy early mistake)
    silently produces vectors of different sizes for documents vs. queries,
    which breaks cosine similarity entirely.
    """

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(stop_words="english")
        self._fitted = False

    def embed(self, texts: List[str]) -> np.ndarray:
        if not self._fitted:
            matrix = self.vectorizer.fit_transform(texts)
            self._fitted = True
        else:
            matrix = self.vectorizer.transform(texts)
        return matrix.toarray()

    def save(self, path: str) -> None:
        import pickle

        with open(os.path.join(path, "tfidf_vectorizer.pkl"), "wb") as f:
            pickle.dump({"vectorizer": self.vectorizer, "fitted": self._fitted}, f)

    def load(self, path: str) -> None:
        import pickle

        fp = os.path.join(path, "tfidf_vectorizer.pkl")
        if os.path.exists(fp):
            with open(fp, "rb") as f:
                state = pickle.load(f)
            self.vectorizer = state["vectorizer"]
            self._fitted = state["fitted"]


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
