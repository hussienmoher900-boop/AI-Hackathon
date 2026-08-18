"""
clean_documents.py
------------------
Runner script for the data cleaning stage of the RAG pipeline.

Loads the PDF, applies the rule-based cleaner, and prints a detailed
before/after comparison showing exactly what each cleaning operation removed.

Usage:
    python scripts/clean_documents.py
    python scripts/clean_documents.py --pdf path/to/custom.pdf
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion.cleaner import clean_documents
from app.ingestion.pdf_loader import load_pdf


# ── Helpers ───────────────────────────────────────────────────────────────────

def _find_pdf(root: Path) -> Path:
    pdfs = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")
    if not pdfs:
        raise FileNotFoundError(f"No PDF file found in: {root}")
    if len(pdfs) > 1:
        print(f"[INFO] Multiple PDFs found. Using: {pdfs[0].name}")
    return pdfs[0]


def _sep(char: str = "-", width: int = 60) -> str:
    return char * width


def _count_pattern(docs, pattern: str) -> int:
    rx = re.compile(pattern)
    return sum(len(rx.findall(d.page_content)) for d in docs)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean PDF documents for the RAG pipeline."
    )
    parser.add_argument(
        "--pdf",
        type=str,
        default=None,
        help="Optional path to PDF. Auto-detected from project root if omitted.",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf).resolve() if args.pdf else _find_pdf(PROJECT_ROOT)

    print(_sep())
    print(f"PDF : {pdf_path}")
    print(_sep())

    # ── Load ───────────────────────────────────────────────────────────────────
    print("\nStep 1: Loading PDF ...")
    raw_docs = load_pdf(str(pdf_path))
    print(f"  Pages loaded : {len(raw_docs)}")

    # ── Clean ──────────────────────────────────────────────────────────────────
    print("\nStep 2: Cleaning documents ...")
    cleaned_docs = clean_documents(raw_docs)
    print(f"  Pages after  : {len(cleaned_docs)}")

    # ── Stats ──────────────────────────────────────────────────────────────────
    raw_chars   = sum(len(d.page_content) for d in raw_docs)
    clean_chars = sum(len(d.page_content) for d in cleaned_docs)
    removed     = raw_chars - clean_chars
    pct         = (removed / raw_chars * 100) if raw_chars else 0

    header_pattern  = r"Biomedicines \d{4}, \d+, \d+\s+\d+ of \d+"
    hyph_pattern    = r"\w-\n\w"
    cit_pattern     = r"\[\d+(?:[,\u2013\-]\d+)*\]"
    crossref_pattern = r"\[CrossRef\]|\[PubMed\]"

    print()
    print(_sep())
    print("CLEANING REPORT")
    print(_sep())
    print(f"  Characters before     : {raw_chars:>10,}")
    print(f"  Characters after      : {clean_chars:>10,}")
    print(f"  Characters removed    : {removed:>10,}  ({pct:.1f}%)")
    print()
    print("  Noise removed per category:")
    print(f"    Running headers      : {_count_pattern(raw_docs, header_pattern):>4}  -> "
          f"{_count_pattern(cleaned_docs, header_pattern):>4}")
    print(f"    Peer-review blocks   : {len([d for d in raw_docs if 'FOR PEER REVIEW' in d.page_content]):>4}  -> "
          f"{len([d for d in cleaned_docs if 'FOR PEER REVIEW' in d.page_content]):>4}  pages")
    print(f"    Hyphenated breaks    : {_count_pattern(raw_docs, hyph_pattern):>4}  -> "
          f"{_count_pattern(cleaned_docs, hyph_pattern):>4}")
    print(f"    Citation refs [n]    : {_count_pattern(raw_docs, cit_pattern):>4}  -> "
          f"{_count_pattern(cleaned_docs, cit_pattern):>4}")
    print(f"    [CrossRef]/[PubMed] : {_count_pattern(raw_docs, crossref_pattern):>4}  -> "
          f"{_count_pattern(cleaned_docs, crossref_pattern):>4}")

    # ── Before / After preview ─────────────────────────────────────────────────
    # Page 1 shows the most noise (running header + peer-review block)
    raw_p1   = next((d for d in raw_docs   if d.metadata["page"] == 1), raw_docs[0])
    clean_p1 = next((d for d in cleaned_docs if d.metadata["page"] == 1), cleaned_docs[0])

    print()
    print(_sep())
    print("BEFORE  (page 1, first 600 chars of raw text):")
    print(_sep("."))
    print(raw_p1.page_content.strip()[:600])
    print(_sep("."))

    print()
    print("AFTER   (page 1, first 600 chars of cleaned text):")
    print(_sep("."))
    print(clean_p1.page_content.strip()[:600])
    print(_sep("."))
    print()


if __name__ == "__main__":
    main()
