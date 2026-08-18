"""
chunk_documents.py
------------------
Runner script for the chunking stage of the RAG pipeline.

Loads the PDF, cleans it, chunks it, and prints a detailed summary
including chunk count, size distribution, and sample chunks.

Usage:
    python scripts/chunk_documents.py
    python scripts/chunk_documents.py --pdf path/to/custom.pdf
    python scripts/chunk_documents.py --chunk-size 600 --chunk-overlap 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_documents,
)
from app.ingestion.cleaner import clean_documents
from app.ingestion.pdf_loader import load_pdf


# ── Helpers ───────────────────────────────────────────────────────────────────

def _find_pdf(root: Path) -> Path:
    pdfs = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")
    if not pdfs:
        raise FileNotFoundError(f"No PDF found in: {root}")
    if len(pdfs) > 1:
        print(f"[INFO] Multiple PDFs found. Using: {pdfs[0].name}")
    return pdfs[0]


def _sep(char: str = "-", width: int = 60) -> str:
    return char * width


def _size_distribution(chunks) -> dict:
    sizes = [len(c.page_content) for c in chunks]
    return {
        "min":    min(sizes),
        "max":    max(sizes),
        "avg":    int(sum(sizes) / len(sizes)),
        "median": sorted(sizes)[len(sizes) // 2],
    }


def _chunks_per_page(chunks) -> dict:
    counts: dict[int, int] = {}
    for c in chunks:
        p = c.metadata["page"]
        counts[p] = counts.get(p, 0) + 1
    return counts


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chunk cleaned PDF documents for the RAG pipeline."
    )
    parser.add_argument("--pdf", type=str, default=None,
                        help="Path to PDF. Auto-detected if omitted.")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
                        help=f"Max characters per chunk. Default: {DEFAULT_CHUNK_SIZE}.")
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP,
                        help=f"Overlap characters. Default: {DEFAULT_CHUNK_OVERLAP}.")
    args = parser.parse_args()

    pdf_path = Path(args.pdf).resolve() if args.pdf else _find_pdf(PROJECT_ROOT)

    print(_sep())
    print(f"PDF         : {pdf_path}")
    print(f"chunk_size  : {args.chunk_size}")
    print(f"chunk_overlap: {args.chunk_overlap}")
    print(_sep())

    # ── Stage 1: Load ─────────────────────────────────────────────────────────
    print("\nStep 1: Loading PDF ...")
    raw_docs = load_pdf(str(pdf_path))
    print(f"  Pages loaded : {len(raw_docs)}")

    # ── Stage 2: Clean ────────────────────────────────────────────────────────
    print("\nStep 2: Cleaning documents ...")
    cleaned = clean_documents(raw_docs)
    print(f"  Pages cleaned : {len(cleaned)}")

    # ── Stage 3: Chunk ────────────────────────────────────────────────────────
    print("\nStep 3: Chunking documents ...")
    chunks = chunk_documents(
        cleaned,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    print(f"  Chunks produced : {len(chunks)}")

    # ── Stats ─────────────────────────────────────────────────────────────────
    dist = _size_distribution(chunks)
    per_page = _chunks_per_page(chunks)

    print()
    print(_sep())
    print("CHUNK STATISTICS")
    print(_sep())
    print(f"  Total chunks    : {len(chunks)}")
    print(f"  Size (chars)")
    print(f"    Min           : {dist['min']}")
    print(f"    Max           : {dist['max']}")
    print(f"    Avg           : {dist['avg']}")
    print(f"    Median        : {dist['median']}")
    print(f"  Chunks per page :")
    for page_no in sorted(per_page):
        bar = "#" * per_page[page_no]
        print(f"    Page {page_no:>2}  [{per_page[page_no]:>2}]  {bar}")

    # ── Sample chunks ─────────────────────────────────────────────────────────
    print()
    print(_sep())
    print("SAMPLE CHUNKS")
    print(_sep())

    # Show chunk 0, the middle chunk, and the last chunk
    sample_indices = sorted({0, len(chunks) // 2, len(chunks) - 1})

    for idx in sample_indices:
        chunk = chunks[idx]
        meta  = chunk.metadata
        print(f"\n[Chunk {meta['chunk_index'] + 1} / {meta['chunk_total']}]"
              f"  page={meta['page']}  chars={len(chunk.page_content)}")
        print(_sep("."))
        print(chunk.page_content.strip()[:400])
        if len(chunk.page_content) > 400:
            print("...")
        print(_sep("."))

    print()


if __name__ == "__main__":
    main()
