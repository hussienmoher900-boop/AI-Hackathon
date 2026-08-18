"""
generate_keywords.py
-------------------------
Generates expected keywords for rag_evaluation_questions.json using the LLM.
"""

import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from app.core.config import settings

def main():
    questions_file = Path("data/evaluation/rag_evaluation_questions.json")
    output_file = Path("data/evaluation/rag_evaluation_keywords.json")

    with open(questions_file, "r", encoding="utf-8") as f:
        questions = json.load(f)

    print("[1] Initializing LLM...")
    llm = ChatGroq(
        model=settings.DEFAULT_MODEL,
        temperature=0.0,
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert medical researcher. For the following question about Fibromyalgia, provide 3 to 5 highly specific keywords or short key phrases that MUST be present in a text to correctly answer it. Output ONLY a comma-separated list of keywords, all lowercase. Example: central sensitization, widespread pain, fatigue"),
        ("human", "{question}")
    ])
    
    chain = prompt | llm

    results = []
    print(f"[2] Generating keywords for {len(questions)} questions...")
    for idx, item in enumerate(questions, 1):
        print(f"  -> Processing [{idx}/{len(questions)}]: {item['question']}")
        try:
            response = chain.invoke({
                "question": item["question"]
            })
            # Parse the comma separated list
            kws = [k.strip().lower() for k in response.content.split(",") if k.strip()]
        except Exception as e:
            print(f"     Error: {e}")
            kws = []
            
        results.append({
            "id": item.get("id", idx),
            "question": item["question"],
            "expected_keywords": kws
        })

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"[3] Done! Saved keywords to {output_file}")

if __name__ == "__main__":
    main()
