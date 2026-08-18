"""
evaluate_custom.py
-----------------
Evaluates the RAG pipeline using Precision@K and Recall (Hit Rate) 
based on generated expected keywords.
"""

import json
import sys
from pathlib import Path

# Add parent directory to path so we can import app modules
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.rag.retriever import build_retriever

def main():
    keywords_file = Path("data/evaluation/rag_evaluation_keywords.json")
    
    if not keywords_file.exists():
        print(f"Error: {keywords_file} not found.")
        print("Please run 'python scripts/generate_keywords.py' first.")
        return

    with open(keywords_file, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    print("Initializing Retrieval Pipeline (with Reranker)...")
    retriever = build_retriever()
    
    total_queries = len(test_data)
    hits = 0
    precision_sum = 0
    
    print("\nStarting Evaluation...")
    for idx, item in enumerate(test_data, 1):
        q = item["question"]
        expected_keywords = [kw.lower() for kw in item["expected_keywords"]]
        
        # Skip questions that have no keywords
        if not expected_keywords:
            print(f"\n[{idx}/{total_queries}] Skipping Query (No keywords): {q}")
            total_queries -= 1
            continue
            
        print(f"\n[{idx}/{total_queries}] Query: {q}")
        print(f"  -> Expected Keywords: {', '.join(expected_keywords)}")
        
        # Retrieve chunks
        docs = retriever.invoke(q)
        
        # Calculate Precision and Recall for this query
        relevant_chunks_retrieved = 0
        found_any = False
        
        for doc in docs:
            content = doc.page_content.lower()
            # If any of the expected keywords are in this chunk, we consider it a "relevant" chunk
            if any(keyword in content for keyword in expected_keywords):
                relevant_chunks_retrieved += 1
                found_any = True
                
        if found_any:
            hits += 1
            
        precision_at_k = relevant_chunks_retrieved / len(docs) if docs else 0
        precision_sum += precision_at_k
        
        print(f"  -> Retrieved {len(docs)} chunks.")
        print(f"  -> Relevant chunks found: {relevant_chunks_retrieved}")
        print(f"  -> Precision@{len(docs)}: {precision_at_k:.2f}")

    if total_queries == 0:
        print("No queries evaluated.")
        return

    overall_recall = hits / total_queries
    average_precision = precision_sum / total_queries

    print("\n" + "="*50)
    print("  === RETRIEVAL EVALUATION RESULTS ===")
    print("="*50)
    print(f"  Average Precision@5: {average_precision:.2f}")
    print(f"  Recall (Hit Rate)  : {overall_recall:.2f}")
    print("="*50)
    print("\nNote: Recall (Hit Rate) measures if we successfully retrieved AT LEAST ONE relevant chunk for the query.")

if __name__ == "__main__":
    main()
