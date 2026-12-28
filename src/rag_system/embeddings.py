from typing import List
from sentence_transformers import SentenceTransformer
import numpy as np

from . import config


# Load the embedding model once at module level so it isn't reloaded on every call
_model = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print(f"Loading embedding model: {config.EMBEDDING_MODEL}")
        _model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _model


def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Embed a list of strings and return a numpy array of shape (n, dim).
    """
    model = get_model()
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    return embeddings


def embed_query(query: str) -> np.ndarray:
    """
    Embed a single query string.
    """
    model = get_model()
    embedding = model.encode([query], convert_to_numpy=True)
    return embedding[0]
