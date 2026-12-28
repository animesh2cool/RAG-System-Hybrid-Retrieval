"""
main.py

Interactive query interface for the RAG system.
Run this after you've indexed your documents with scripts/ingest.py.

Usage:
    python scripts/main.py
"""

import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_system.rag_pipeline import RAGPipeline
from src.rag_system import config


def print_result(result: dict):
    print("\n" + "=" * 60)
    print("ANSWER:")
    print(result["answer"])

    if result.get("hyde_query"):
        print("\n[HyDE] Hypothetical document used for retrieval:")
        print(result["hyde_query"][:200] + "..." if len(result["hyde_query"]) > 200 else result["hyde_query"])

    print("\nSOURCES:")
    for i, (doc, score) in enumerate(result["retrieved_docs"], start=1):
        source = doc.metadata.get("source", "unknown")
        snippet = doc.page_content.strip()[:120].replace("\n", " ")
        print(f"  [{i}] score={score:.4f} | {os.path.basename(source)}: {snippet}...")

    print("=" * 60 + "\n")


def main():
    if not config.GROQ_API_KEY:
        print("ERROR: GROQ_API_KEY is not set. Check your .env file.")
        sys.exit(1)

    print("=== RAG System ===")
    print("Loading indexes...")

    pipeline = RAGPipeline()
    try:
        pipeline.load_indexes(config.FAISS_INDEX_PATH)
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        print("Run `python scripts/ingest.py` first to build the indexes.")
        sys.exit(1)

    print("\nType your question (or 'quit' to exit):\n")

    while True:
        try:
            query = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not query:
            continue

        if query.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        result = pipeline.query(query, use_hyde=True)
        print_result(result)


if __name__ == "__main__":
    main()
