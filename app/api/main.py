"""
main.py
-------
FastAPI application for the biomedical RAG system.

Exposes a single REST endpoint:
    POST /ask
        Request body : {"question": str, "k": int (optional, default 5)}
        Response body: {"answer": str, "sources": [...]}

The Chroma vector store and RAG chain are loaded once at startup and
reused across all requests (no re-embedding per call).
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()   # load environment variables from .env

from app.api.routes import router
from app.api.dependencies import load_app_state, clear_app_state
from app.core.config import settings

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the vector store and chain once when the server starts."""
    load_app_state()
    yield
    clear_app_state()

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title=settings.PROJECT_NAME,
    description=(
        "Ask questions about the biomedical research papers and get "
        "grounded answers with source citations from the documents."
    ),
    version=settings.VERSION,
    lifespan=lifespan,
)

# Allow all origins for hackathon use (tighten for production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(router)
