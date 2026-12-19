"""
chunking.py
-----------
Two chunking strategies for splitting documents before embedding:

1. fixed_size_chunk   -- the naive baseline. Splits on a fixed character
                         count with overlap. Fast, but can slice a chunk
                         mid-thought and break sentences across boundaries.

2. semantic_chunk     -- "smart" chunking. Splits the document into
                         sentences, embeds each sentence, and starts a new
                         chunk whenever the semantic similarity between
                         consecutive sentences drops below a threshold
                         (i.e. the topic shifts). This keeps each chunk
                         internally coherent, which matters a lot for
                         retrieval quality: a chunk that mixes two unrelated
                         topics is a worse match for either topic's query.

Both return a list of Chunk objects so downstream code (embeddings,
vector store) doesn't care which strategy produced them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass
class Chunk:
    text: str
    index: int
    metadata: dict = field(default_factory=dict)


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s")


def is_heading(sentence: str) -> bool:
    """True if `sentence` is a markdown heading line (e.g. '## Vector Stores')."""
    return bool(_HEADING_RE.match(sentence))


def _split_paragraph(paragraph: str) -> List[str]:
    paragraph = re.sub(r"\s+", " ", paragraph).strip()
    if not paragraph:
        return []
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(paragraph) if s.strip()]


def split_sentences(text: str) -> List[str]:
    """
    Lightweight sentence splitter (no external NLP model required).

    Wrapped lines inside a paragraph are joined back together, but blank
    lines and markdown heading lines are always boundaries. A heading has
    no closing punctuation, so without this it would be glued onto the end
    of the previous section's last sentence.
    """
    sentences: List[str] = []
    paragraph: List[str] = []

    def flush():
        sentences.extend(_split_paragraph(" ".join(paragraph)))
        paragraph.clear()

    for line in text.splitlines():
        if not line.strip():
            flush()
        elif is_heading(line):
            flush()
            sentences.append(line.strip())
        else:
            paragraph.append(line)
    flush()
    return sentences


def fixed_size_chunk(text: str, chunk_size: int = 500, overlap: int = 50) -> List[Chunk]:
    """Baseline chunker: fixed character window with overlap."""
    text = text.strip()
    chunks: List[Chunk] = []
    start = 0
    idx = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(Chunk(text=chunk_text, index=idx, metadata={"strategy": "fixed_size"}))
            idx += 1
        if end == len(text):
            break
        start = end - overlap
    return chunks


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def semantic_chunk(
    text: str,
    embedder,
    similarity_threshold: float = 0.45,
    max_chunk_sentences: int = 8,
    min_chunk_sentences: int = 2,
) -> List[Chunk]:
    """
    Smart chunker: groups consecutive sentences that are semantically
    similar into one chunk, and starts a new chunk when the topic shifts
    (similarity between consecutive sentence embeddings drops below
    `similarity_threshold`) or the chunk hits `max_chunk_sentences`.

    `embedder` must implement .embed(list[str]) -> np.ndarray (see
    embeddings.py). Any embedding backend can be plugged in here.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []

    vectors = embedder.embed(sentences)

    chunks: List[Chunk] = []
    current: List[str] = [sentences[0]]
    idx = 0

    for i in range(1, len(sentences)):
        # A heading always starts a new chunk, so it stays with the section
        # it introduces. (Consecutive headings, e.g. a title followed by a
        # section heading, are kept together rather than split apart.)
        if is_heading(sentences[i]) and not all(is_heading(s) for s in current):
            chunks.append(
                Chunk(
                    text=" ".join(current),
                    index=idx,
                    metadata={"strategy": "semantic", "n_sentences": len(current)},
                )
            )
            idx += 1
            current = [sentences[i]]
            continue

        sim = _cosine_sim(vectors[i - 1], vectors[i])
        topic_shift = sim < similarity_threshold
        chunk_full = len(current) >= max_chunk_sentences
        # Headings don't count towards the minimum, so a chunk is never just
        # a heading plus a single sentence.
        can_close = sum(not is_heading(s) for s in current) >= min_chunk_sentences

        if (topic_shift or chunk_full) and can_close:
            chunks.append(
                Chunk(
                    text=" ".join(current),
                    index=idx,
                    metadata={"strategy": "semantic", "n_sentences": len(current)},
                )
            )
            idx += 1
            current = [sentences[i]]
        else:
            current.append(sentences[i])

    if current:
        chunks.append(
            Chunk(
                text=" ".join(current),
                index=idx,
                metadata={"strategy": "semantic", "n_sentences": len(current)},
            )
        )

    return chunks
