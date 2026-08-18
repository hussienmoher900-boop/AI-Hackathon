"""
run_evaluation.py
-----------------
Evaluates the RAG pipeline using ragas (Context Precision and Context Recall).
Reads test questions and ground truths from data/evaluation/rag_evaluation_ground_truths.json.
"""

import os
import sys
import json
from pathlib import Path

# Add parent directory to path so we can import app modules
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import context_precision, context_recall
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from app.rag.retriever import build_retriever
from dotenv import load_dotenv
from app.core.config import settings

# Load env variables (GROQ_API_KEY)
load_dotenv()

def main():
    ground_truths_file = Path("data/evaluation/rag_evaluation_ground_truths.json")
    
    if not ground_truths_file.exists():
        print(f"Error: {ground_truths_file} not found.")
        print("Please run 'python scripts/generate_ground_truths.py' first.")
        return

    with open(ground_truths_file, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    print("[1] Initializing Evaluator Models...")
    # LLM acting as the Judge
    judge_llm = ChatGroq(model=settings.DEFAULT_MODEL, temperature=0) 
    # Embeddings for semantic checks
    judge_embeddings = HuggingFaceEmbeddings(model_name=settings.DEFAULT_EMBEDDING_MODEL)

    print("[2] Initializing Retrieval Pipeline (with Reranker)...")
    # Our custom Reranker retriever
    retriever = build_retriever()
    
    questions = []
    ground_truths = []
    contexts = []
    
    print("[3] Retrieving Contexts for Test Queries...")
    for idx, item in enumerate(test_data, 1):
        q = item["question"]
        gt = item["ground_truth"]
        
        # Skip questions that the LLM couldn't answer from the PDF
        if not gt or "not found in document" in gt.lower():
            print(f"  -> Skipping Query {idx} (No ground truth): {q}")
            continue
            
        print(f"  -> Query {idx}: {q}")
        
        # Retrieve chunks (This will use MMR + CrossEncoder Reranking)
        docs = retriever.invoke(q)
        
        # Ragas expects contexts as a list of strings
        doc_texts = [doc.page_content for doc in docs]
        
        questions.append(q)
        ground_truths.append(gt)
        contexts.append(doc_texts)
        
    print(f"[4] Preparing Ragas Dataset with {len(questions)} items...")
    dataset = Dataset.from_dict({
        "question": questions,
        "ground_truth": ground_truths,
        "contexts": contexts
    })

    print("[5] Running LLM-as-a-Judge Evaluation (This may take a minute)...")
    result = evaluate(
        dataset,
        metrics=[context_precision, context_recall],
        llm=judge_llm,
        embeddings=judge_embeddings
    )
    
    print("\n" + "="*50)
    print("  🏆 RETRIEVAL EVALUATION RESULTS 🏆")
    print("="*50)
    print(f"  Context Precision: {result.get('context_precision', 0.0):.4f}")
    print(f"  Context Recall:    {result.get('context_recall', 0.0):.4f}")
    print("="*50)
    print("\nNote:")
    print("- Context Precision measures if the relevant chunks were ranked highest.")
    print("- Context Recall measures if all necessary information to answer the question was retrieved.")

if __name__ == "__main__":
    main()
