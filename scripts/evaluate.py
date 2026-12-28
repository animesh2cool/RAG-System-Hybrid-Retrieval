"""
evaluate.py

Run RAGAS evaluation on a small test set.
Edit the QUESTIONS and GROUND_TRUTHS lists below to match your documents.

Usage:
    python scripts/evaluate.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_system.rag_pipeline import RAGPipeline
from src.rag_system.evaluation import run_ragas_eval
from src.rag_system import config


# ------------------------------------------------------------------
# Edit these with questions relevant to your documents
# ------------------------------------------------------------------
QUESTIONS = [
    "What is the main topic covered in the documents?",
    "Can you summarize the key points?",
    "What are the main findings or conclusions?",
]

# Ground truths are optional but improve context_precision scoring.
# Set to None to skip, or provide a list matching QUESTIONS.
GROUND_TRUTHS = None
# GROUND_TRUTHS = [
#     "Expected answer for question 1.",
#     "Expected answer for question 2.",
#     "Expected answer for question 3.",
# ]
# ------------------------------------------------------------------


def main():
    if not config.GROQ_API_KEY:
        print("ERROR: GROQ_API_KEY is not set. Check your .env file.")
        sys.exit(1)

    print("=== RAGAS Evaluation ===\n")

    pipeline = RAGPipeline()
    try:
        pipeline.load_indexes(config.FAISS_INDEX_PATH)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print("Run `python scripts/ingest.py` first.")
        sys.exit(1)

    scores = run_ragas_eval(pipeline, QUESTIONS, GROUND_TRUTHS)

    print("\n" + "=" * 40)
    print("RAGAS Evaluation Results:")
    print("=" * 40)
    for metric, score in scores.items():
        print(f"  {metric:<25} {score:.4f}")
    print("=" * 40)
    print("\nScore guide: 1.0 = perfect, 0.0 = worst")


if __name__ == "__main__":
    main()
