from typing import List, Tuple

from openai import OpenAI
from langchain_core.documents import Document

from .vector_store import FAISSVectorStore
from .bm25_retriever import BM25Retriever
from .hybrid_retriever import HybridRetriever
from .hyde import get_hyde_query
from .reranker import rerank
from . import config


client = OpenAI(
    api_key=config.GROQ_API_KEY,
    base_url=config.GROQ_BASE_URL,
)


SYSTEM_PROMPT = """You are a helpful assistant. Answer the user's question based only on the provided context.
If the context does not contain enough information to answer the question, say "I don't have enough information to answer that."
Be concise and accurate. Do not make things up."""


def build_context_string(docs: List[Tuple[Document, float]]) -> str:
    """
    Format retrieved documents into a context string for the LLM prompt.
    """
    parts = []
    for i, (doc, score) in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        parts.append(f"[{i}] Source: {source}\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(parts)


def generate_answer(query: str, context: str) -> str:
    """
    Call the LLM with the query and retrieved context to generate an answer.
    """
    user_message = f"""Context:
{context}

Question: {query}

Answer:"""

    response = client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,
        max_tokens=512,
    )

    return response.choices[0].message.content.strip()


class RAGPipeline:
    """
    Full RAG pipeline:
      1. HyDE query rewriting
      2. Hybrid retrieval (dense + BM25)
      3. Cross-encoder reranking
      4. LLM generation with context
    """

    def __init__(self):
        self.vector_store = FAISSVectorStore()
        self.bm25_retriever = BM25Retriever()
        self.hybrid_retriever = None

    def load_indexes(self, path: str = config.FAISS_INDEX_PATH):
        """
        Load pre-built FAISS and BM25 indexes from disk.
        """
        self.vector_store.load(path)
        self.bm25_retriever.load(path)
        self.hybrid_retriever = HybridRetriever(self.vector_store, self.bm25_retriever)
        print("RAG pipeline ready.")

    def query(self, user_query: str, use_hyde: bool = True) -> dict:
        """
        Run a full RAG query.

        Returns a dict with:
          - answer: the generated answer
          - retrieved_docs: final reranked documents used as context
          - hyde_query: the hypothetical document used for retrieval (if HyDE was used)
        """
        if self.hybrid_retriever is None:
            raise RuntimeError("Indexes not loaded. Call load_indexes() first.")

        # step 1: HyDE query rewriting
        retrieval_query = user_query
        hyde_doc = None
        if use_hyde:
            hyde_doc = get_hyde_query(user_query)
            retrieval_query = hyde_doc

        # step 2: hybrid retrieval
        candidates = self.hybrid_retriever.retrieve(retrieval_query)

        # step 3: cross-encoder reranking
        # we rerank using the original query, not the hypothetical doc
        reranked = rerank(user_query, candidates, top_k=config.RERANK_TOP_K)

        # step 4: generate answer
        context = build_context_string(reranked)
        answer = generate_answer(user_query, context)

        return {
            "answer": answer,
            "retrieved_docs": reranked,
            "hyde_query": hyde_doc,
        }
