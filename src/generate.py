"""
generate.py
-----------
Turns retrieved chunks + a user question into an answer. Three backends,
same interface — swap freely without touching the rest of the pipeline:

- EchoGenerator      : no API key needed. Returns the retrieved context
                        directly, so the retrieval half of the pipeline can
                        be demoed/tested with zero cost and no network call.
- OpenAIGenerator     : answers using ChatGPT (gpt-4o-mini by default).
- AnthropicGenerator  : answers using Claude (claude-sonnet family).
"""

from __future__ import annotations

import os
from typing import List

from .chunking import Chunk

SYSTEM_PROMPT = (
    "You are a personal knowledge assistant. Answer the user's question "
    "using ONLY the provided context chunks. If the context does not "
    "contain the answer, say so explicitly instead of guessing. Cite which "
    "chunk number(s) you used."
)


def _chunk_label(c: Chunk) -> str:
    source = c.metadata.get("source")
    return f"[Chunk {c.index} | {source}]" if source else f"[Chunk {c.index}]"


def _format_context(chunks: List[Chunk]) -> str:
    return "\n\n".join(f"{_chunk_label(c)} {c.text}" for c in chunks)


class Generator:
    def generate(self, query: str, chunks: List[Chunk]) -> str:
        raise NotImplementedError


class EchoGenerator(Generator):
    """Offline fallback: no LLM call, just surfaces the retrieved context."""

    def generate(self, query: str, chunks: List[Chunk]) -> str:
        if not chunks:
            return "No relevant context found for that question."
        return f"(offline mode - showing retrieved context for: '{query}')\n\n" + _format_context(
            chunks
        )


class OpenAIGenerator(Generator):
    def __init__(self, model: str = "gpt-4o-mini"):
        from openai import OpenAI

        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.model = model

    def generate(self, query: str, chunks: List[Chunk]) -> str:
        context = _format_context(chunks)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
            ],
        )
        return response.choices[0].message.content


class AnthropicGenerator(Generator):
    def __init__(self, model: str = "claude-sonnet-4-6"):
        import anthropic

        self.client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model

    def generate(self, query: str, chunks: List[Chunk]) -> str:
        context = _format_context(chunks)
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}],
        )
        return response.content[0].text


def get_generator(name: str = "echo") -> Generator:
    name = name.lower()
    if name == "echo":
        return EchoGenerator()
    if name == "openai":
        return OpenAIGenerator()
    if name in ("anthropic", "claude"):
        return AnthropicGenerator()
    raise ValueError(f"Unknown generator backend: {name}")
