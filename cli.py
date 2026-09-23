"""
cli.py
------
Usage:
    python cli.py ingest sample_docs/sample_notes.md
    python cli.py ask "What does the document say about X?"
    python cli.py demo          # ingest the sample doc and run a few example questions

By default this runs fully offline (TF-IDF embeddings + echo generator —
no API keys required). To use real embeddings / LLM answers, set:
    EMBEDDER=openai (or sentence-transformers)
    GENERATOR=anthropic (or openai)
and the matching API key as an environment variable.
"""


import argparse
import os
import sys

from src.rag_pipeline import PersonalKnowledgeAssistant

STORE_PATH = ".pka_store"


def build_assistant() -> PersonalKnowledgeAssistant:
    return PersonalKnowledgeAssistant(
        embedder=os.environ.get("EMBEDDER", "tfidf"),
        generator=os.environ.get("GENERATOR", "echo"),
        chunk_strategy=os.environ.get("CHUNK_STRATEGY", "semantic"),
    )


def cmd_ingest(args):
    assistant = build_assistant()
    with open(args.path, "r", encoding="utf-8") as f:
        text = f.read()
    n = assistant.ingest(text, source=args.path)
    os.makedirs(STORE_PATH, exist_ok=True)
    assistant.store.save(STORE_PATH)
    assistant.embedder.save(STORE_PATH)
    print(f"Ingested {n} chunks from {args.path} -> saved to {STORE_PATH}/")


def cmd_ask(args):
    assistant = build_assistant()
    assistant.embedder.load(STORE_PATH)
    assistant.store = assistant.store.load(STORE_PATH)
    answer = assistant.ask(args.question, top_k=args.top_k)
    print(answer)


def cmd_demo(_args):
    assistant = build_assistant()
    with open("sample_docs/sample_notes.md", "r", encoding="utf-8") as f:
        text = f.read()
    n = assistant.ingest(text, source="sample_docs/sample_notes.md")
    print(f"Ingested {n} chunks from the sample document.\n")

    demo_questions = [
        "What is smart chunking and why does it matter?",
        "What embedding backends does this project support?",
        "How is the vector store implemented?",
    ]
    for q in demo_questions:
        print(f"Q: {q}")
        print(assistant.ask(q, top_k=2))
        print("-" * 60)


def main():
    parser = argparse.ArgumentParser(description="Personal Knowledge Assistant (RAG)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest a document into the knowledge base")
    p_ingest.add_argument("path")
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="Ask a question against the ingested knowledge base")
    p_ask.add_argument("question")
    p_ask.add_argument("--top_k", type=int, default=4)
    p_ask.set_defaults(func=cmd_ask)

    p_demo = sub.add_parser("demo", help="Ingest the sample doc and run example questions")
    p_demo.set_defaults(func=cmd_demo)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    main()
