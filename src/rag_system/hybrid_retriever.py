from typing import List, Tuple, Dict

from langchain_core.documents import Document

from .vector_store import FAISSVectorStore
from .bm25_retriever import BM25Retriever
from . import config


def reciprocal_rank_fusion(
    dense_results: List[Tuple[Document, float]],
    bm25_results: List[Tuple[Document, float]],
    k: int = 60,
) -> List[Tuple[Document, float]]:
    """
    Merge dense and BM25 results using Reciprocal Rank Fusion (RRF).
    RRF score = 1 / (rank + k) — higher rank means lower position in list.

    Using content as the document key to deduplicate across retrievers.
    """
    rrf_scores: Dict[str, float] = {}
    doc_map: Dict[str, Document] = {}

    for rank, (doc, _) in enumerate(dense_results):
        key = doc.page_content
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rank + 1 + k)
        doc_map[key] = doc

    for rank, (doc, _) in enumerate(bm25_results):
        key = doc.page_content
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rank + 1 + k)
        doc_map[key] = doc

    # sort by final RRF score
    sorted_keys = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)

    merged = [(doc_map[key], rrf_scores[key]) for key in sorted_keys]
    return merged


class HybridRetriever:
    """
    Combines dense (FAISS) and sparse (BM25) retrieval with RRF merging.
    """

    def __init__(self, vector_store: FAISSVectorStore, bm25_retriever: BM25Retriever):
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever

    def retrieve(
        self,
        query: str,
        dense_top_k: int = config.DENSE_TOP_K,
        bm25_top_k: int = config.BM25_TOP_K,
        hybrid_top_k: int = config.HYBRID_TOP_K,
    ) -> List[Tuple[Document, float]]:
        """
        Retrieve documents using both dense and BM25, then merge with RRF.
        """
        # dense retrieval
        dense_results = self.vector_store.search(query, top_k=dense_top_k)

        # BM25 sparse retrieval
        bm25_results = self.bm25_retriever.search(query, top_k=bm25_top_k)

        # merge results
        merged = reciprocal_rank_fusion(dense_results, bm25_results)

        return merged[:hybrid_top_k]
