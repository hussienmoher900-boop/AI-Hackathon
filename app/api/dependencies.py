from fastapi import HTTPException
from typing import Any
from app.rag.retriever import build_retriever
from app.rag.chain import build_rag_chain
from app.core.config import settings

# App state (loaded once at startup)
_state: dict[str, Any] = {}

def get_retriever():
    if "retriever" not in _state:
        raise HTTPException(
            status_code=503,
            detail="RAG index not loaded. Run 'python scripts/build_index.py' first."
        )
    return _state["retriever"]

def get_chain():
    if "chain" not in _state:
        raise HTTPException(
            status_code=503,
            detail="RAG chain not loaded. Run 'python scripts/build_index.py' first."
        )
    return _state["chain"]

def load_app_state():
    print(f"[startup] Loading Chroma index from: {settings.CHROMA_DIR}")
    try:
        retriever = build_retriever(persist_dir=settings.CHROMA_DIR)
        chain = build_rag_chain(retriever)
        _state["retriever"] = retriever
        _state["chain"] = chain
        print("[startup] RAG chain ready [OK]")
    except FileNotFoundError as e:
        print(f"[startup] WARNING: {e}")
        print("[startup] Run 'python scripts/build_index.py' first to build the index.")

def clear_app_state():
    _state.clear()
