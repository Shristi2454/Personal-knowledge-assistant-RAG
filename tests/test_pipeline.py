import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.chunking import Chunk
from src.rag_pipeline import NO_CONTEXT_MESSAGE, PersonalKnowledgeAssistant
from src.vector_store import VectorStore

RAG_DOC = (
    "# Vector Stores\n\n"
    "A vector store indexes embeddings for similarity search. "
    "It returns the stored vectors closest to a query embedding.\n"
)
FRUIT_DOC = "Bananas are yellow fruit. Apples are red fruit. Grapes grow in bunches."


def test_ingest_adds_to_existing_knowledge_base_across_save_and_load(tmp_path):
    a = PersonalKnowledgeAssistant()
    a.ingest(RAG_DOC, source="rag.md")
    a.save(str(tmp_path))

    b = PersonalKnowledgeAssistant()
    b.load(str(tmp_path))
    b.ingest(FRUIT_DOC, source="fruit.md")
    b.save(str(tmp_path))

    c = PersonalKnowledgeAssistant()
    c.load(str(tmp_path))
    assert {ch.metadata["source"] for ch in c.store.chunks} == {"rag.md", "fruit.md"}
    assert c.retrieve("vector store", top_k=1)[0][0].metadata["source"] == "rag.md"
    assert c.retrieve("bananas", top_k=1)[0][0].metadata["source"] == "fruit.md"


def test_chunk_numbers_are_unique_across_documents():
    a = PersonalKnowledgeAssistant()
    a.ingest(RAG_DOC, source="rag.md")
    a.ingest(FRUIT_DOC, source="fruit.md")
    indexes = [c.index for c in a.store.chunks]
    assert indexes == list(range(len(indexes)))


def test_unrelated_question_returns_no_context():
    a = PersonalKnowledgeAssistant()
    a.ingest(RAG_DOC, source="rag.md")
    assert a.retrieve("zzzz qqqq") == []
    assert a.ask("zzzz qqqq") == NO_CONTEXT_MESSAGE


def test_ingest_empty_text_adds_nothing():
    a = PersonalKnowledgeAssistant()
    assert a.ingest("   \n\n ", source="empty.md") == 0
    assert len(a.store) == 0
    assert a.ask("anything") == NO_CONTEXT_MESSAGE


def test_empty_store_saves_and_loads(tmp_path):
    VectorStore().save(str(tmp_path))
    assert len(VectorStore.load(str(tmp_path))) == 0


def test_load_missing_store_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        PersonalKnowledgeAssistant().load(str(tmp_path / "nope"))


def test_load_with_different_embedder_is_refused(tmp_path):
    store = VectorStore()
    store.embedder_name = "OpenAIEmbedder"
    store.add([Chunk(text="x", index=0)], np.ones((1, 3)))
    store.save(str(tmp_path))
    with pytest.raises(ValueError, match="OpenAIEmbedder"):
        PersonalKnowledgeAssistant().load(str(tmp_path))


def test_search_rejects_query_of_wrong_size():
    store = VectorStore()
    store.add([Chunk(text="x", index=0)], np.ones((1, 3)))
    with pytest.raises(ValueError):
        store.search(np.ones(4))


def run_cli(*args, cwd, env_extra=None):
    env = {**os.environ, **(env_extra or {})}
    return subprocess.run(
        [sys.executable, os.path.join(ROOT, "cli.py"), *args],
        cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8",
    )


def test_cli_ask_before_ingest_gives_clear_error(tmp_path):
    r = run_cli("ask", "hi", cwd=tmp_path, env_extra={"PKA_STORE": str(tmp_path / "store")})
    assert r.returncode == 1
    assert "No knowledge base found" in r.stderr
    assert "Traceback" not in r.stderr


def test_cli_works_from_another_directory(tmp_path):
    r = run_cli("demo", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert "Ingested" in r.stdout


def test_env_file_parsing_strips_inline_comments(tmp_path, monkeypatch):
    import cli

    env = tmp_path / ".env"
    env.write_text(
        "# comment\nPKA_T1=tfidf   # tfidf | openai\nPKA_T2=\"a # b\"\nPKA_T3=x#y\nPKA_T4=\n",
        encoding="utf-8",
    )
    for k in ("PKA_T1", "PKA_T2", "PKA_T3", "PKA_T4"):
        monkeypatch.delenv(k, raising=False)
    cli.load_env_file(str(env))
    assert os.environ["PKA_T1"] == "tfidf"
    assert os.environ["PKA_T2"] == "a # b"
    assert os.environ["PKA_T3"] == "x#y"
    assert os.environ["PKA_T4"] == ""


def test_env_file_does_not_override_real_environment(tmp_path, monkeypatch):
    import cli

    env = tmp_path / ".env"
    env.write_text("PKA_T5=from_file\n", encoding="utf-8")
    monkeypatch.setenv("PKA_T5", "from_env")
    cli.load_env_file(str(env))
    assert os.environ["PKA_T5"] == "from_env"
