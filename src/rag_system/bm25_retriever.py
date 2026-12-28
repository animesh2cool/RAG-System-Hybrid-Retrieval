import pickle
import os
from typing import List, Tuple

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

from . import config


class BM25Retriever:
    """
    BM25 sparse retriever.
    Tokenizes documents and uses BM25Okapi for keyword-based search.
    """

    def __init__(self):
        self.bm25 = None
        self.documents: List[Document] = []

    def build(self, documents: List[Document]):
        """
        Build the BM25 index from a list of documents.
        """
        self.documents = documents
        # simple whitespace tokenization — works fine for English text
        tokenized_corpus = [doc.page_content.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_corpus)
        print(f"BM25 index built with {len(documents)} documents")

    def search(self, query: str, top_k: int = config.BM25_TOP_K) -> List[Tuple[Document, float]]:
        """
        Search with BM25.
        Returns (document, score) tuples sorted by score descending.
        """
        if self.bm25 is None:
            raise RuntimeError("BM25 index not built. Call build() first.")

        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        # get top-k indices
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # skip docs with zero relevance
                results.append((self.documents[idx], float(scores[idx])))

        return results

    def save(self, path: str = config.FAISS_INDEX_PATH):
        """
        Save BM25 index to disk alongside the FAISS index.
        """
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "bm25.pkl"), "wb") as f:
            pickle.dump({"bm25": self.bm25, "documents": self.documents}, f)
        print(f"Saved BM25 index to {path}/bm25.pkl")

    def load(self, path: str = config.FAISS_INDEX_PATH):
        """
        Load BM25 index from disk.
        """
        bm25_file = os.path.join(path, "bm25.pkl")
        if not os.path.exists(bm25_file):
            raise FileNotFoundError(
                f"BM25 index not found at '{bm25_file}'. Run scripts/ingest.py first."
            )

        with open(bm25_file, "rb") as f:
            data = pickle.load(f)

        self.bm25 = data["bm25"]
        self.documents = data["documents"]
        print(f"Loaded BM25 index with {len(self.documents)} documents")
