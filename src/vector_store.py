"""
vector_store.py
----------------
A small vector store implemented from first principles with numpy, rather
than pulling in a heavier library (Chroma, FAISS, etc). For a personal-scale
knowledge base (hundreds to low thousands of chunks) brute-force cosine
similarity is plenty fast, and building it by hand is a deliberate choice:
it makes the retrieval step fully transparent instead of a black box, which
matters when you need to explain and debug *why* a chunk was retrieved.

Swapping this out for FAISS/Chroma later would only mean replacing this one
file — the rest of the pipeline talks to it through `add()` and `search()`.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import List, Optional, Tuple

import numpy as np

from .chunking import Chunk

VECTORS_FILE = "vectors.npy"
CHUNKS_FILE = "chunks.json"
META_FILE = "meta.json"


class VectorStore:
    def __init__(self):
        self._vectors: List[np.ndarray] = []
        self._chunks: List[Chunk] = []
        # Name of the embedding backend that produced the vectors. Vectors
        # from different backends live in different spaces (and usually have
        # different sizes), so a store must only be queried with its own.
        self.embedder_name: Optional[str] = None

    @property
    def chunks(self) -> List[Chunk]:
        return list(self._chunks)

    def add(self, chunks: List[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"Got {len(chunks)} chunks but {len(vectors)} vectors.")
        for chunk, vector in zip(chunks, vectors):
            vector = np.asarray(vector, dtype=np.float32)
            if self._vectors and vector.shape != self._vectors[0].shape:
                raise ValueError(
                    f"Vector size {vector.shape[0]} does not match the store's "
                    f"{self._vectors[0].shape[0]}. Were these made by a different embedder?"
                )
            self._chunks.append(chunk)
            self._vectors.append(vector)

    def replace(self, chunks: List[Chunk], vectors: np.ndarray) -> None:
        """Swap in a whole new set of chunks and vectors (used after a refit)."""
        self._chunks, self._vectors = [], []
        self.add(chunks, vectors)

    def __len__(self) -> int:
        return len(self._chunks)

    def search(
        self, query_vector: np.ndarray, top_k: int = 4, min_score: float = 0.0
    ) -> List[Tuple[Chunk, float]]:
        """
        Return up to `top_k` (chunk, cosine score) pairs, best first. Only
        chunks scoring strictly above `min_score` are returned, so by default
        a chunk with no similarity at all to the query is never returned.
        """
        if not self._vectors:
            return []

        matrix = np.vstack(self._vectors)
        q = np.asarray(query_vector, dtype=np.float32)
        if q.shape[0] != matrix.shape[1]:
            raise ValueError(
                f"Query vector size {q.shape[0]} does not match the store's "
                f"{matrix.shape[1]}. Was the query embedded with a different embedder?"
            )

        matrix_norms = np.linalg.norm(matrix, axis=1)
        q_norm = np.linalg.norm(q)
        denom = matrix_norms * q_norm
        denom[denom == 0] = 1e-8

        scores = (matrix @ q) / denom
        top_indices = np.argsort(-scores)[:top_k]

        return [
            (self._chunks[i], float(scores[i])) for i in top_indices if scores[i] > min_score
        ]

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        matrix = np.vstack(self._vectors) if self._vectors else np.zeros((0, 0), dtype=np.float32)
        np.save(os.path.join(path, VECTORS_FILE), matrix)
        with open(os.path.join(path, CHUNKS_FILE), "w", encoding="utf-8") as f:
            json.dump([asdict(c) for c in self._chunks], f, indent=2, ensure_ascii=False)
        with open(os.path.join(path, META_FILE), "w", encoding="utf-8") as f:
            json.dump({"embedder": self.embedder_name}, f, indent=2)

    @staticmethod
    def exists(path: str) -> bool:
        return os.path.exists(os.path.join(path, VECTORS_FILE)) and os.path.exists(
            os.path.join(path, CHUNKS_FILE)
        )

    @classmethod
    def load(cls, path: str) -> "VectorStore":
        if not cls.exists(path):
            raise FileNotFoundError(f"No knowledge base found at {path}")
        store = cls()
        vectors = np.load(os.path.join(path, VECTORS_FILE))
        with open(os.path.join(path, CHUNKS_FILE), encoding="utf-8") as f:
            raw_chunks = json.load(f)
        meta_path = os.path.join(path, META_FILE)
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as f:
                store.embedder_name = json.load(f).get("embedder")
        store._chunks = [Chunk(**c) for c in raw_chunks]
        store._vectors = [v for v in vectors] if len(raw_chunks) else []
        return store
