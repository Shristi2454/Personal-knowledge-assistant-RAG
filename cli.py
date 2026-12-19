"""
cli.py
------
Usage:
    python cli.py ingest sample_docs/sample_notes.md
    python cli.py ask "What does the document say about X?"
    python cli.py demo          # ingest the sample doc and run a few example questions

Each `ingest` adds to the knowledge base; it does not replace what is
already there. To start over, delete the .pka_store/ folder.

By default this runs fully offline (TF-IDF embeddings + echo generator —
no API keys required). To use real embeddings / LLM answers, set these in
a .env file next to this script, or as environment variables:
    EMBEDDER=openai (or sentence-transformers)
    GENERATOR=anthropic (or openai)
and the matching API key. Real environment variables win over .env.
"""


import argparse
import os
import sys

from src.rag_pipeline import PersonalKnowledgeAssistant

HERE = os.path.dirname(os.path.abspath(__file__))
ENV_FILE = os.path.join(HERE, ".env")


class CLIError(Exception):
    """An error with a message meant for the user, shown without a traceback."""


def load_env_file(path: str) -> None:
    """
    Minimal .env loader (no python-dotenv dependency). Handles KEY=VALUE
    lines, blank lines, '#' comment lines, trailing ' # comments' on
    unquoted values, and quoted values. Never overrides a variable that is
    already set in the real environment.
    """
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key.startswith("export "):
                key = key[len("export "):].strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            else:
                # Strip a trailing comment: '#' preceded by whitespace.
                for i, ch in enumerate(value):
                    if ch == "#" and (i == 0 or value[i - 1].isspace()):
                        value = value[:i].rstrip()
                        break
            if key and key not in os.environ:
                os.environ[key] = value


load_env_file(ENV_FILE)

# Paths are anchored to this script, not the current directory, so the CLI
# works the same wherever it is run from. PKA_STORE overrides the store path.
STORE_PATH = os.environ.get("PKA_STORE") or os.path.join(HERE, ".pka_store")
SAMPLE_DOC = os.path.join(HERE, "sample_docs", "sample_notes.md")


def build_assistant() -> PersonalKnowledgeAssistant:
    return PersonalKnowledgeAssistant(
        embedder=os.environ.get("EMBEDDER") or "tfidf",
        generator=os.environ.get("GENERATOR") or "echo",
        chunk_strategy=os.environ.get("CHUNK_STRATEGY") or "semantic",
    )


def read_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        raise CLIError(f"File not found: {path}")
    except UnicodeDecodeError:
        raise CLIError(f"{path} is not a UTF-8 text file (only plain text/markdown is supported).")


def load_store(assistant: PersonalKnowledgeAssistant) -> None:
    try:
        assistant.load(STORE_PATH)
    except FileNotFoundError:
        raise CLIError(
            f"No knowledge base found at {STORE_PATH}.\n"
            f"Ingest a document first:  python cli.py ingest path/to/notes.md"
        )


def cmd_ingest(args):
    assistant = build_assistant()
    text = read_text(args.path)
    if assistant.store.exists(STORE_PATH):
        load_store(assistant)
    n = assistant.ingest(text, source=args.path)
    if n == 0:
        print(f"No text found in {args.path}; nothing was ingested.")
        return
    assistant.save(STORE_PATH)
    print(
        f"Ingested {n} chunks from {args.path} -> {STORE_PATH} "
        f"({len(assistant.store)} chunks in the knowledge base)"
    )


def cmd_ask(args):
    assistant = build_assistant()
    load_store(assistant)
    print(assistant.ask(args.question, top_k=args.top_k, min_score=args.min_score))


def cmd_demo(_args):
    # The demo works in memory only; it never touches your saved knowledge base.
    assistant = build_assistant()
    n = assistant.ingest(read_text(SAMPLE_DOC), source="sample_docs/sample_notes.md")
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

    p_ingest = sub.add_parser("ingest", help="Add a document to the knowledge base")
    p_ingest.add_argument("path")
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="Ask a question against the ingested knowledge base")
    p_ask.add_argument("question")
    p_ask.add_argument("--top_k", type=int, default=4)
    p_ask.add_argument(
        "--min_score",
        type=float,
        default=0.0,
        help="Only use chunks whose similarity to the question is above this (default 0.0). "
        "Raise it (e.g. 0.2-0.3) with neural embedders, which rarely score exactly 0.",
    )
    p_ask.set_defaults(func=cmd_ask)

    p_demo = sub.add_parser("demo", help="Ingest the sample doc and run example questions")
    p_demo.set_defaults(func=cmd_demo)

    args = parser.parse_args()

    # Print UTF-8 so non-ASCII text from your documents doesn't come out
    # garbled (or crash) on a Windows console or pipe.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    try:
        args.func(args)
    except (CLIError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except ImportError as e:
        print(
            f"Error: {e}. The backend chosen by EMBEDDER/GENERATOR needs an optional "
            f"package; see requirements.txt.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
