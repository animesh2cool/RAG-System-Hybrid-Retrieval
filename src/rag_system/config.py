import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

# Groq chat settings
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Embedding model (sentence-transformers)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# Cross-encoder for reranking
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# Chunking settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Retrieval settings
DENSE_TOP_K = 10        # how many docs to fetch via dense retrieval
BM25_TOP_K = 10         # how many docs to fetch via BM25
HYBRID_TOP_K = 20       # total candidates after merging
RERANK_TOP_K = 5        # final top-k after reranking

# Paths
FAISS_INDEX_PATH = str(PROJECT_ROOT / "faiss_index")
DOCS_DIR = str(PROJECT_ROOT / "data" / "sample_docs")
