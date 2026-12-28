from typing import List, Tuple

from sentence_transformers import CrossEncoder
from langchain_core.documents import Document

from . import config


# load the cross-encoder once
_cross_encoder = None


def get_cross_encoder() -> CrossEncoder:
    global _cross_encoder
    if _cross_encoder is None:
        print(f"Loading cross-encoder: {config.RERANKER_MODEL}")
        _cross_encoder = CrossEncoder(config.RERANKER_MODEL)
    return _cross_encoder


def rerank(
    query: str,
    candidates: List[Tuple[Document, float]],
    top_k: int = config.RERANK_TOP_K,
) -> List[Tuple[Document, float]]:
    """
    Rerank candidate documents using a cross-encoder model.

    Cross-encoders look at the (query, document) pair together, giving
    much more accurate relevance scores than bi-encoders, at the cost of speed.
    That's why we only rerank the top candidates, not the entire corpus.
    """
    if not candidates:
        return []

    cross_encoder = get_cross_encoder()

    # build (query, doc_text) pairs for the cross-encoder
    pairs = [(query, doc.page_content) for doc, _ in candidates]

    scores = cross_encoder.predict(pairs)

    # attach cross-encoder scores and sort
    scored = list(zip([doc for doc, _ in candidates], scores.tolist()))
    scored.sort(key=lambda x: x[1], reverse=True)

    return scored[:top_k]
