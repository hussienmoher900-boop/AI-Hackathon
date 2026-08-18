"""
_inspect_chroma.py
------------------
Diagnostic tool to inspect the Chroma vector database.

Shows:
  1. DB summary       — collection name, total chunks, embedding dim
  2. First N chunks   — page_content preview + metadata for each chunk
  3. Similarity search — runs a test query and prints ranked results

Usage:
    python scripts/_inspect_chroma.py
    python scripts/_inspect_chroma.py --query "fibromyalgia treatment" --k 5 --preview 10
"""

from __future__ import annotations

import sys
# Force UTF-8 output on Windows (cp1252/cp1256 terminals can't handle box-drawing chars)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import argparse
import textwrap
from pathlib import Path

# Ensure project root on path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ingestion.embedder import (
    load_vector_store,
    similarity_search,
    DEFAULT_PERSIST_DIR,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_MODEL_NAME,
)

# ── ANSI colours (works in PowerShell / Windows Terminal) ─────────────────────
BOLD   = "\033[1m"
CYAN   = "\033[96m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RESET  = "\033[0m"
DIM    = "\033[2m"
RED    = "\033[91m"

SEP  = CYAN + "-" * 72 + RESET
SEP2 = DIM  + "." * 72 + RESET


def _banner(title: str) -> None:
    print(f"\n{SEP}")
    print(f"  {BOLD}{CYAN}{title}{RESET}")
    print(SEP)


def _chunk_preview(content: str, width: int = 68, max_lines: int = 3) -> str:
    """Wrap and truncate chunk content for display."""
    wrapped = textwrap.fill(content.strip(), width=width)
    lines = wrapped.splitlines()
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][:width - 4] + " ..."
    return "\n    ".join(lines)


def inspect(
    persist_dir: str = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    model_name: str = DEFAULT_MODEL_NAME,
    query: str = "What are the symptoms and treatment options for fibromyalgia?",
    k: int = 5,
    preview_n: int = 8,
) -> None:

    # ── Load store ────────────────────────────────────────────────────────────
    print(f"\n{BOLD}Loading Chroma DB from '{persist_dir}'…{RESET}")
    store = load_vector_store(
        persist_dir=persist_dir,
        collection_name=collection_name,
        model_name=model_name,
    )
    collection = store._collection
    total = collection.count()

    # ── 1. Summary ────────────────────────────────────────────────────────────
    _banner("[DB]  CHROMA DB SUMMARY")
    print(f"  {'Persist directory:':<22} {Path(persist_dir).resolve()}")
    print(f"  {'Collection name:':<22} {GREEN}{collection_name}{RESET}")
    print(f"  {'Total chunks stored:':<22} {GREEN}{total}{RESET}")
    print(f"  {'Embedding model:':<22} {model_name}")

    # Peek at embedding dimension from first record
    peek = collection.get(limit=1, include=["embeddings"])
    if peek["embeddings"] is not None and len(peek["embeddings"]) > 0:
        dim = len(peek["embeddings"][0])
        print(f"  {'Embedding dimensions:':<22} {dim}")

    # ── 2. Chunk previews ─────────────────────────────────────────────────────
    _banner(f"[CHUNKS]  FIRST {preview_n} CHUNKS")
    result = collection.get(limit=preview_n, include=["documents", "metadatas"])

    for i, (doc, meta) in enumerate(zip(result["documents"], result["metadatas"])):
        chunk_idx = meta.get("chunk_index", i)
        page      = meta.get("page", "?")
        source    = Path(meta.get("source", "?")).name

        print(f"\n  {BOLD}[Chunk {chunk_idx:>3}]{RESET}  "
              f"{DIM}page={page}  source={source}{RESET}")
        print(f"    {_chunk_preview(doc)}")
        if i < preview_n - 1:
            print(f"  {SEP2}")

    # ── 3. Similarity search ──────────────────────────────────────────────────
    _banner(f"[SEARCH]  SIMILARITY SEARCH  (k={k})")
    print(f"  {BOLD}Query:{RESET} \"{YELLOW}{query}{RESET}\"\n")

    results = similarity_search(store, query, k=k)

    for rank, doc in enumerate(results, start=1):
        meta   = doc.metadata
        page   = meta.get("page", "?")
        c_idx  = meta.get("chunk_index", "?")
        source = Path(meta.get("source", "?")).name

        print(f"  {GREEN}#{rank}{RESET}  chunk_index={c_idx}  page={page}  source={source}")
        print(f"     {_chunk_preview(doc.page_content, max_lines=4)}")
        print()

    # ── Done ──────────────────────────────────────────────────────────────────
    print(SEP)
    print(f"  {BOLD}DONE  Inspection complete.{RESET}  {total} chunks | {len(results)} results returned.")
    print(SEP + "\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Inspect the Chroma vector DB (summary, chunks, similarity search)."
    )
    p.add_argument("--dir",        default=DEFAULT_PERSIST_DIR,     help="Chroma persist directory")
    p.add_argument("--collection", default=DEFAULT_COLLECTION_NAME, help="Collection name")
    p.add_argument("--model",      default=DEFAULT_MODEL_NAME,       help="Embedding model name")
    p.add_argument("--query",      default="What are the symptoms and treatment options for fibromyalgia?",
                   help="Test similarity-search query")
    p.add_argument("--k",          default=5,  type=int, help="Number of results to return")
    p.add_argument("--preview",    default=8,  type=int, help="Number of chunks to preview")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    inspect(
        persist_dir=args.dir,
        collection_name=args.collection,
        model_name=args.model,
        query=args.query,
        k=args.k,
        preview_n=args.preview,
    )
