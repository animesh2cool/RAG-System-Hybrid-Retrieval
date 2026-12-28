"""
ingest.py

Run this script to load documents from data/sample_docs/,
chunk them, and build the FAISS and BM25 indexes.

Usage:
    python scripts/ingest.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_system.document_loader import load_and_chunk
from src.rag_system.vector_store import FAISSVectorStore
from src.rag_system.bm25_retriever import BM25Retriever
from src.rag_system import config


def main():
    print("=== Document Ingestion ===\n")

    # load and chunk documents
    chunks = load_and_chunk(config.DOCS_DIR)

    if not chunks:
        print("No chunks to index. Exiting.")
        return

    # build FAISS index
    print("\nBuilding FAISS vector index...")
    vector_store = FAISSVectorStore()
    vector_store.build(chunks)
    vector_store.save(config.FAISS_INDEX_PATH)

    # build BM25 index
    print("\nBuilding BM25 index...")
    bm25 = BM25Retriever()
    bm25.build(chunks)
    bm25.save(config.FAISS_INDEX_PATH)

    print(f"\nDone! Indexed {len(chunks)} chunks into '{config.FAISS_INDEX_PATH}/'")


if __name__ == "__main__":
    main()
