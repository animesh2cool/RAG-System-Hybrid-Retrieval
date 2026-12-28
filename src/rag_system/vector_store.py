import os
import pickle
from typing import List, Tuple

import faiss
import numpy as np
from langchain_core.documents import Document

from .embeddings import embed_texts, embed_query
from . import config


class FAISSVectorStore:
    """
    Simple FAISS-based vector store that stores documents and their embeddings.
    Supports save/load to disk.
    """

    def __init__(self):
        self.index = None
        self.documents: List[Document] = []
        self.dimension = None

    def build(self, documents: List[Document]):
        """
        Build the index from a list of LangChain Document objects.
        """
        texts = [doc.page_content for doc in documents]
        self.documents = documents

        print("Generating embeddings for all chunks...")
        embeddings = embed_texts(texts)

        self.dimension = embeddings.shape[1]

        # use IndexFlatIP for cosine similarity (normalize first)
        faiss.normalize_L2(embeddings)
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings)

        print(f"FAISS index built with {self.index.ntotal} vectors (dim={self.dimension})")

    def search(self, query: str, top_k: int = config.DENSE_TOP_K) -> List[Tuple[Document, float]]:
        """
        Search the index for the most similar documents.
        Returns a list of (document, score) tuples.
        """
        query_vec = embed_query(query).astype("float32").reshape(1, -1)
        faiss.normalize_L2(query_vec)

        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.documents[idx], float(score)))

        return results

    def save(self, path: str = config.FAISS_INDEX_PATH):
        """
        Save the FAISS index and document list to disk.
        """
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "documents.pkl"), "wb") as f:
            pickle.dump(self.documents, f)
        print(f"Saved FAISS index to {path}/")

    def load(self, path: str = config.FAISS_INDEX_PATH):
        """
        Load the FAISS index and documents from disk.
        """
        index_file = os.path.join(path, "index.faiss")
        docs_file = os.path.join(path, "documents.pkl")

        if not os.path.exists(index_file) or not os.path.exists(docs_file):
            raise FileNotFoundError(
                f"Index not found at '{path}'. Run scripts/ingest.py first to build the index."
            )

        self.index = faiss.read_index(index_file)
        with open(docs_file, "rb") as f:
            self.documents = pickle.load(f)

        print(f"Loaded FAISS index with {self.index.ntotal} vectors from {path}/")
