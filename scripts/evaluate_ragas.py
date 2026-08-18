import os
import sys

# Add parent directory to path so we can import app modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import context_precision, context_recall
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from app.rag.retriever import build_retriever
from dotenv import load_dotenv

# Load env variables (GROQ_API_KEY)
load_dotenv()

def main():
    print("[1] Initializing Evaluator Models...")
    # LLM acting as the Judge
    judge_llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0) 
    # Embeddings for semantic checks
    judge_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    print("[2] Initializing Retrieval Pipeline (with Reranker)...")
    # Our custom Reranker retriever
    retriever = build_retriever()
    
    # Test questions and their ground truth answers based on the PDF content
    test_data = [
        {
            "question": "What is fibromyalgia?",
            "ground_truth": "Fibromyalgia is a chronic functional pathology characterized by widespread musculoskeletal pain, often accompanied by fatigue, sleep disturbances, anxiety, and depression."
        },
        {
            "question": "What is the role of central sensitization in fibromyalgia?",
            "ground_truth": "Central sensitization amplifies neuronal signaling within the central nervous system, leading to increased pain perception, lowered pain thresholds, and widespread hyperalgesia and allodynia."
        },
        {
            "question": "What scales or questionnaires are used to assess fibromyalgia symptoms?",
            "ground_truth": "The Fibromyalgia Impact Questionnaire (FIQ) is commonly used to measure the progress, status, and outcomes of patients with fibromyalgia."
        }
    ]

    questions = []
    ground_truths = []
    contexts = []
    
    print("[3] Retrieving Contexts for Test Queries...")
    for idx, item in enumerate(test_data, 1):
        q = item["question"]
        print(f"  -> Query {idx}: {q}")
        
        # Retrieve chunks (This will use MMR + CrossEncoder Reranking)
        docs = retriever.invoke(q)
        
        # Ragas expects contexts as a list of strings
        doc_texts = [doc.page_content for doc in docs]
        
        questions.append(q)
        ground_truths.append(item["ground_truth"])
        contexts.append(doc_texts)
        
    print("[4] Preparing Ragas Dataset...")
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
