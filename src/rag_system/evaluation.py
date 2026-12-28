"""
RAGAS evaluation module.

RAGAS measures three things:
  - faithfulness:       does the answer stick to the retrieved context?
  - answer_relevancy:   does the answer actually address the question?
  - context_precision:  are the retrieved chunks actually relevant to the question?

Usage:
  from src.rag_system.evaluation import run_ragas_eval
  results = run_ragas_eval(pipeline, test_questions)
"""

from typing import List, Dict

from datasets import Dataset
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision

from .rag_pipeline import RAGPipeline
from . import config


def build_ragas_dataset(
    pipeline: RAGPipeline,
    questions: List[str],
    ground_truths: List[str] = None,
) -> Dataset:
    """
    Run the RAG pipeline on each question and collect outputs into
    the format RAGAS expects.
    """
    records = []

    for i, question in enumerate(questions):
        print(f"Evaluating question {i+1}/{len(questions)}: {question[:60]}...")

        result = pipeline.query(question)

        answer = result["answer"]
        # pull out just the text from the reranked docs
        contexts = [doc.page_content for doc, _ in result["retrieved_docs"]]

        record = {
            "question": question,
            "answer": answer,
            "contexts": contexts,
        }

        if ground_truths is not None:
            record["ground_truth"] = ground_truths[i]

        records.append(record)

    return Dataset.from_list(records)


def run_ragas_eval(
    pipeline: RAGPipeline,
    questions: List[str],
    ground_truths: List[str] = None,
) -> Dict[str, float]:
    """
    Run RAGAS evaluation and return a dict of metric scores.
    """
    dataset = build_ragas_dataset(pipeline, questions, ground_truths)

    metrics = [faithfulness, answer_relevancy, context_precision]
    llm = ChatGroq(
        api_key=config.GROQ_API_KEY,
        model=config.GROQ_MODEL,
        temperature=0,
    )
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)

    print("\nRunning RAGAS evaluation...")
    result = evaluate(dataset, metrics=metrics, llm=llm, embeddings=embeddings)

    scores = {
        "faithfulness": round(result["faithfulness"], 4),
        "answer_relevancy": round(result["answer_relevancy"], 4),
        "context_precision": round(result["context_precision"], 4),
    }

    return scores
