"""
build_index.py
--------------
End-to-end pipeline runner for RAG Stages 1–4.

Executes the full ingestion pipeline:
    PDF -> load -> clean -> chunk -> embed -> Chroma

Usage:
    python scripts/build_index.py
    python scripts/build_index.py --pdf path/to/file.pdf --out chroma_db

The resulting Chroma index is persisted to disk and can be loaded at query
time with load_vector_store() from app.ingestion.embedder without
re-processing the PDF.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()   # load .env vars (GROQ_API_KEY, CHROMA_DIR, etc.)

# Ensure the project root is on the path when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ingestion.pdf_loader import load_pdf
from app.ingestion.cleaner import clean_documents
from app.ingestion.chunker import chunk_documents
from app.ingestion.embedder import build_vector_store
from app.core.config import settings


def build_index(
    pdf_path: str,
    persist_dir: str | None = None,
    collection_name: str | None = None,
) -> None:
    """Run the full Stages 1-4 pipeline and persist the Chroma index.

    Args:
        pdf_path:        Path to the source PDF file.
        persist_dir:     Where to write the Chroma DB.
        collection_name: Chroma collection name.
    """
    persist_dir = persist_dir or settings.CHROMA_DIR
    collection_name = collection_name or settings.DEFAULT_COLLECTION_NAME

    t0 = time.time()

    # ── Stage 1: Load ─────────────────────────────────────────────────────────
    print(f"\n[Stage 1] Loading PDF: {pdf_path}")
    raw_docs = load_pdf(pdf_path)
    print(f"          Loaded {len(raw_docs)} pages.")

    # ── Stage 2: Clean ────────────────────────────────────────────────────────
    print("\n[Stage 2] Cleaning documents…")
    clean_docs = clean_documents(raw_docs)
    dropped = len(raw_docs) - len(clean_docs)
    print(f"          {len(clean_docs)} pages kept, {dropped} dropped (noise-only).")

    # ── Stage 3: Chunk ────────────────────────────────────────────────────────
    print("\n[Stage 3] Chunking documents…")
    chunks = chunk_documents(clean_docs)
    print(f"          {len(chunks)} chunks produced.")

    # ── Stage 4: Embed + Store ────────────────────────────────────────────────
    print("\n[Stage 4] Embedding and storing in Chroma…")
    build_vector_store(
        chunks=chunks,
        persist_dir=persist_dir,
        collection_name=collection_name,
    )

    elapsed = time.time() - t0
    print(f"\n[DONE] Index built in {elapsed:.1f}s")
    print(f"   Chroma DB saved to: {Path(persist_dir).resolve()}")
    print(f"   Collection:         '{collection_name}'")
    print(f"   Total chunks:       {len(chunks)}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the RAG vector index from a PDF file (Stages 1–4).",
    )
    parser.add_argument(
        "--pdf",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "data" / "raw" / "biomedicines-12-01543.pdf"),
        help="Path to the PDF file to ingest.",
    )
    parser.add_argument(
        "--out",
        default=settings.CHROMA_DIR,
        help=f"Chroma persist directory (default: {settings.CHROMA_DIR}).",
    )
    parser.add_argument(
        "--collection",
        default=settings.DEFAULT_COLLECTION_NAME,
        help=f"Chroma collection name (default: '{settings.DEFAULT_COLLECTION_NAME}').",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    build_index(
        pdf_path=args.pdf,
        persist_dir=args.out,
        collection_name=args.collection,
    )
