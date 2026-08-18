from fastapi import APIRouter, Depends, HTTPException
from typing import Any
from app.api.schemas import AskRequest, AskResponse, SourceChunk
from app.api.dependencies import get_chain, get_retriever, _state
from app.core.config import settings
from app.rag.chain import ask as rag_ask

router = APIRouter()

@router.get("/", tags=["Health"])
async def root():
    """Health check — returns API status."""
    ready = "retriever" in _state and "chain" in _state
    return {
        "status": "ok" if ready else "index_not_loaded",
        "message": (
            "RAG API is ready. POST to /ask to query the document."
            if ready else
            "Index not loaded. Run build_index.py first."
        ),
    }

@router.get("/health", tags=["Health"])
async def health():
    """Detailed health status."""
    return {
        "chroma_dir": settings.CHROMA_DIR,
        "index_loaded": "retriever" in _state,
        "chain_ready": "chain" in _state,
    }

@router.post("/ask", response_model=AskResponse, tags=["RAG"])
async def ask_question(
    request: AskRequest,
    chain: Any = Depends(get_chain),
    retriever: Any = Depends(get_retriever)
):
    """Answer a question using the RAG pipeline.

    Retrieves the most relevant chunks from the indexed PDF, then uses
    the Groq LLM to generate a grounded, cited answer.
    """
    try:
        result = rag_ask(
            chain=chain,
            retriever=retriever,
            question=request.question,
            chat_history=request.chat_history,
        )
    except EnvironmentError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG chain error: {e}")

    # Build source previews
    sources = []
    for doc in result["sources"]:
        sources.append(
            SourceChunk(
                page=doc.metadata.get("page", -1),
                chunk_index=doc.metadata.get("chunk_index", -1),
                text_preview=doc.page_content[:200],
            )
        )

    return AskResponse(
        answer=result["answer"],
        sources=sources,
        model=settings.DEFAULT_MODEL,
    )
