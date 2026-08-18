import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.rag.retriever import build_retriever
from sentence_transformers import CrossEncoder # to ensure it prints gracefully

def main():
    print("Initializing Retrieval Pipeline (with Reranker)...")
    retriever = build_retriever()
    
    # Simple Ground Truth Dataset (Query -> Expected keywords that MUST be in a relevant chunk)
    test_data = [
        {
            "question": "What is fibromyalgia?",
            "expected_keywords": ["chronic functional pathology", "widespread musculoskeletal pain"]
        },
        {
            "question": "What is the role of central sensitization in fibromyalgia?",
            "expected_keywords": ["amplifying neuronal signaling", "increased pain perception"]
        },
        {
            "question": "What scales or questionnaires are used to assess fibromyalgia symptoms?",
            "expected_keywords": ["fibromyalgia impact questionnaire", "fiq"]
        },
        {
            "question": "How is the pharmacological treatment of fibromyalgia described?",
            "expected_keywords": ["pharmacological treatment", "antidepressants", "gabapentinoids"]
        }
    ]

    total_queries = len(test_data)
    hits = 0  # For Recall (did we find the answer at all?)
    precision_sum = 0 # For Average Precision@K
    
    print("\nStarting Evaluation...")
    for idx, item in enumerate(test_data, 1):
        q = item["question"]
        expected_keywords = [kw.lower() for kw in item["expected_keywords"]]
        print(f"\n[{idx}/{total_queries}] Query: {q}")
        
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

    overall_recall = hits / total_queries
    average_precision = precision_sum / total_queries

    print("\n" + "="*50)
    print("  🏆 RETRIEVAL EVALUATION RESULTS 🏆")
    print("="*50)
    print(f"  Average Precision@5: {average_precision:.2f}")
    print(f"  Recall (Hit Rate)  : {overall_recall:.2f}")
    print("="*50)
    print("\nNote: Recall (Hit Rate) measures if we successfully retrieved AT LEAST ONE relevant chunk for the query.")

if __name__ == "__main__":
    main()
