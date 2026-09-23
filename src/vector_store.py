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
from typing import List, Tuple

import numpy as np

from .chunking import Chunk


class VectorStore:
    def __init__(self):
        self._vectors: List[np.ndarray] = []
        self._chunks: List[Chunk] = []

    def add(self, chunks: List[Chunk], vectors: np.ndarray) -> None:
        for chunk, vector in zip(chunks, vectors):
            self._chunks.append(chunk)
            self._vectors.append(np.asarray(vector, dtype=np.float32))

    def __len__(self) -> int:
        return len(self._chunks)

    def search(self, query_vector: np.ndarray, top_k: int = 4) -> List[Tuple[Chunk, float]]:
        if not self._vectors:
            return []

        matrix = np.vstack(self._vectors)
        q = np.asarray(query_vector, dtype=np.float32)

        matrix_norms = np.linalg.norm(matrix, axis=1)
        q_norm = np.linalg.norm(q)
        denom = matrix_norms * q_norm
        denom[denom == 0] = 1e-8

        scores = (matrix @ q) / denom
        top_indices = np.argsort(-scores)[:top_k]

        return [(self._chunks[i], float(scores[i])) for i in top_indices]

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        np.save(os.path.join(path, "vectors.npy"), np.vstack(self._vectors))
        with open(os.path.join(path, "chunks.json"), "w") as f:
            json.dump([asdict(c) for c in self._chunks], f, indent=2)

    @classmethod
    def load(cls, path: str) -> "VectorStore":
        store = cls()
        vectors = np.load(os.path.join(path, "vectors.npy"))
        with open(os.path.join(path, "chunks.json")) as f:
            raw_chunks = json.load(f)
        store._chunks = [Chunk(**c) for c in raw_chunks]
        store._vectors = [v for v in vectors]
        return store
