"""
generate_ground_truths.py
-------------------------
Generates ground truth answers for rag_evaluation_questions.json by passing
the full PDF text to the LLM.
"""

import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load env variables (GROQ_API_KEY)
load_dotenv()

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from app.core.config import settings

def main():
    questions_file = Path("data/evaluation/rag_evaluation_questions.json")
    output_file = Path("data/evaluation/rag_evaluation_ground_truths.json")
    pdf_dump_file = Path("scripts/_pdf_dump.txt")

    if not questions_file.exists():
        print(f"Error: {questions_file} not found.")
        return

    if not pdf_dump_file.exists():
        print(f"Error: {pdf_dump_file} not found. Please run scripts/_inspect_pdf.py first.")
        return

    with open(questions_file, "r", encoding="utf-8") as f:
        questions = json.load(f)

    with open(pdf_dump_file, "r", encoding="utf-8") as f:
        full_text = f.read()

    print("[1] Initializing LLM...")
    llm = ChatGroq(
        model=settings.DEFAULT_MODEL,
        temperature=0.0,
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert medical researcher. Answer the following question based ONLY on the provided text. Provide a concise, factual answer. If the text does not contain the answer, say 'Not found in document.'\n\nTEXT:\n{context}"),
        ("human", "{question}")
    ])
    
    chain = prompt | llm

    results = []
    print(f"[2] Generating ground truths for {len(questions)} questions...")
    for idx, item in enumerate(questions, 1):
        print(f"  -> Processing [{idx}/{len(questions)}]: {item['question']}")
        
        try:
            response = chain.invoke({
                "context": full_text,
                "question": item["question"]
            })
            answer = response.content.strip()
        except Exception as e:
            print(f"     Error: {e}")
            answer = ""
            
        results.append({
            "id": item.get("id", idx),
            "question": item["question"],
            "ground_truth": answer
        })

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"[3] Done! Saved ground truths to {output_file}")

if __name__ == "__main__":
    main()
