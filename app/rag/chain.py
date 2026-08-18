"""
chain.py
--------
RAG chain module for the RAG pipeline (Stage 5b).

Builds a Retrieval-Augmented Generation chain that:
    1. Receives a user question and chat history.
    2. Rewrites the question into a standalone query using the history (History-Aware Retriever).
    3. Retrieves the top-k most relevant chunks from Chroma via the retriever.
    4. Formats them into a grounded prompt.
    5. Calls Groq's LLM to generate an answer.
    6. Returns the answer text and the source chunks used.
"""

from __future__ import annotations

import os
from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from app.core.config import settings

# ── Prompts ───────────────────────────────────────────────────────────────────

# 1. Condense Question Prompt: Rewrites follow-up questions to be standalone
CONDENSE_QUESTION_SYSTEM_PROMPT = """\
Given a chat history and the latest user question \
which might reference context in the chat history, \
formulate a standalone question which can be understood \
without the chat history. Do NOT answer the question, \
just reformulate it if needed and otherwise return it as is.\
"""

CONDENSE_QUESTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", CONDENSE_QUESTION_SYSTEM_PROMPT),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# 2. Main QA Prompt
SYSTEM_PROMPT = """\
You are a biomedical research assistant specializing in fibromyalgia.
Answer the user's question using ONLY the context passages provided below.
Be precise, cite specific details from the context, and keep your answer concise.
If the context does not contain enough information to answer the question,
say "I don't have enough information in the document to answer that." — do NOT
make up facts.

Context:
{context}
"""

QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])


# ── Public API ────────────────────────────────────────────────────────────────

def build_rag_chain(
    retriever: Any,
    model_name: str | None = None,
    temperature: float | None = None,
) -> Any:
    """Assemble and return the Conversational RAG chain.

    The chain signature:
        Input:  {"input": str, "chat_history": list}
        Output: dict with "answer" and "context" (source docs)
    """
    model_name = model_name or settings.DEFAULT_MODEL
    temperature = temperature if temperature is not None else settings.DEFAULT_TEMPERATURE

    key = settings.GROQ_API_KEY or os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise EnvironmentError(
            "GROQ_API_KEY environment variable is not set.\n"
            "Get a free key at https://console.groq.com"
        )

    llm = ChatGroq(
        model=model_name,
        temperature=temperature,
        api_key=key,
    )

    # 1. History-Aware Retriever (Rewrites query based on history)
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, CONDENSE_QUESTION_PROMPT
    )

    # 2. Document QA Chain (Stuffs documents into the prompt)
    question_answer_chain = create_stuff_documents_chain(
        llm, QA_PROMPT
    )

    # 3. Final Retrieval Chain
    rag_chain = create_retrieval_chain(
        history_aware_retriever, question_answer_chain
    )

    return rag_chain


def ask(
    chain: Any,
    retriever: Any,
    question: str,
    chat_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Run the Conversational RAG chain and return the answer with source documents."""
    if not question or not question.strip():
        raise ValueError("question must be a non-empty string.")

    if chat_history is None:
        chat_history = []
        
    # Convert dict chat history to tuples if needed, though dicts with 'role' and 'content' usually work.
    # Langchain can take tuples: [("human", "hi"), ("ai", "hello")] or BaseMessage objects.
    formatted_history = []
    for msg in chat_history:
        role = "ai" if msg.get("role") == "assistant" else "human"
        formatted_history.append((role, msg.get("content", "")))

    # Run the full chain
    result = chain.invoke({
        "input": question,
        "chat_history": formatted_history
    })

    return {
        "answer": result["answer"],
        "sources": result["context"], # create_retrieval_chain puts source docs in "context"
    }
