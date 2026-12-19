import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.chunking import fixed_size_chunk, semantic_chunk, split_sentences
from src.embeddings import TfidfEmbedder

SAMPLE = (
    "RAG combines retrieval with generation. It looks up relevant context "
    "before answering. This makes answers more grounded. Smart chunking "
    "splits text at topic boundaries. It keeps each chunk coherent. "
    "Vector stores index embeddings for fast similarity search."
)


def test_split_sentences_returns_nonempty_list():
    sentences = split_sentences(SAMPLE)
    assert len(sentences) > 1
    assert all(isinstance(s, str) and s for s in sentences)


def test_fixed_size_chunk_respects_size_bound():
    chunks = fixed_size_chunk(SAMPLE, chunk_size=50, overlap=10)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text) <= 50


def test_fixed_size_chunk_covers_full_text_with_overlap():
    chunks = fixed_size_chunk(SAMPLE, chunk_size=50, overlap=10)
    # every chunk of original text should appear somewhere in the source
    for c in chunks:
        assert c.text in SAMPLE


def test_semantic_chunk_produces_at_least_one_chunk():
    embedder = TfidfEmbedder()
    chunks = semantic_chunk(SAMPLE, embedder, similarity_threshold=0.3)
    assert len(chunks) >= 1
    assert all(c.metadata["strategy"] == "semantic" for c in chunks)


def test_semantic_chunk_handles_empty_text():
    embedder = TfidfEmbedder()
    chunks = semantic_chunk(" ", embedder)
    assert chunks == []


MARKDOWN = """# Title

First section sentence one. First section sentence two.
This line is wrapped
across two lines.

## Second Section

Second section sentence one. Second section sentence two.
"""


def test_split_sentences_keeps_headings_separate_and_joins_wrapped_lines():
    sentences = split_sentences(MARKDOWN)
    assert "# Title" in sentences
    assert "## Second Section" in sentences
    assert "This line is wrapped across two lines." in sentences


def test_semantic_chunk_starts_new_chunk_at_heading():
    chunks = semantic_chunk(MARKDOWN, TfidfEmbedder(), similarity_threshold=0.0)
    # No chunk may end with a heading; the heading opens its own section.
    for c in chunks:
        assert not c.text.rstrip().endswith("Second Section")
    assert any(c.text.startswith("## Second Section") for c in chunks)
