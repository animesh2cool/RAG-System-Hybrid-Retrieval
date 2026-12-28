# Production RAG System with Hybrid Retrieval

A Retrieval-Augmented Generation (RAG) system that combines dense semantic search with BM25 sparse retrieval, HyDE query rewriting, and cross-encoder reranking. Evaluated using the RAGAS framework.

## Features

- **Hybrid Retrieval**: Combines dense vector search (sentence-transformers + FAISS) with BM25 sparse retrieval
- **HyDE Query Rewriting**: Generates a hypothetical document to improve retrieval for sparse queries
- **Cross-Encoder Reranking**: Re-ranks retrieved documents using a cross-encoder model for better precision
- **RAGAS Evaluation**: Measures faithfulness, answer relevance, and context precision
- **Document Ingestion**: Loads from local files (PDF, TXT, MD), with optional GitHub/Notion/Slack loaders

## Project Structure

```
rag-system/
├── src/
│   └── rag_system/
│       ├── document_loader.py  # Load and chunk documents
│       ├── embeddings.py       # Dense embeddings
│       ├── vector_store.py     # FAISS vector store
│       ├── bm25_retriever.py   # BM25 sparse retriever
│       ├── hybrid_retriever.py # Dense + BM25 with RRF
│       ├── hyde.py             # HyDE query rewriting
│       ├── reranker.py         # Cross-encoder reranking
│       ├── rag_pipeline.py     # End-to-end RAG pipeline
│       ├── evaluation.py       # RAGAS evaluation
│       └── config.py           # Environment and model settings
├── scripts/
│   ├── ingest.py               # Build retrieval indexes
│   ├── main.py                 # Interactive query interface
│   └── evaluate.py             # Run RAGAS evaluation
├── data/
│   └── sample_docs/           # Put your documents here
├── requirements.txt
└── .env.example
```

## Setup

1. **Clone the repo and install dependencies:**

```bash
pip install -r requirements.txt
```

2. **Set up your environment variables:**

```bash
cp .env.example .env
# Then edit .env and add your Groq API key as GROQ_API_KEY
```

3. **Add your documents** to `data/sample_docs/` (supports `.txt`, `.pdf`, `.md`)

4. **Index the documents:**

```bash
python scripts/ingest.py
```

5. **Run the query interface:**

```bash
python scripts/main.py
```

6. **Run RAGAS evaluation** (optional):

```bash
python scripts/evaluate.py
```

## How It Works

1. **Ingestion**: Documents are loaded, split into chunks, and indexed in both FAISS (dense) and BM25 (sparse).
2. **Query**: When a user asks a question:
   - HyDE generates a hypothetical answer to improve retrieval
   - Dense retrieval finds semantically similar chunks
   - BM25 retrieval finds keyword-matching chunks
   - Results are merged (Reciprocal Rank Fusion)
   - Cross-encoder reranks the top candidates
   - GPT generates the final answer with context
3. **Evaluation**: RAGAS scores faithfulness, answer relevance, and context precision.

## Requirements

- Python 3.9+
- Groq API key (for generation and HyDE)
