"""
parse_pdf.py
------------
Runner script for the PDF parsing stage of the RAG pipeline.

Automatically locates the PDF file in the project root, calls the parser,
and prints a human-readable summary of what was extracted.

Usage:
    python scripts/parse_pdf.py
    python scripts/parse_pdf.py --pdf path/to/custom.pdf
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# ── Resolve project root so the script works from any working directory ───────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion.pdf_loader import load_pdf


# ── Helpers ───────────────────────────────────────────────────────────────────

def _find_pdf_in_project(root: Path) -> Path:
    """Return the single PDF found directly inside *root*.

    Raises:
        FileNotFoundError: If no PDF is found.
        RuntimeError: If multiple PDFs are found (reports all candidates).
    """
    pdfs = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"]

    if not pdfs:
        raise FileNotFoundError(
            f"No PDF file found in project root: {root}\n"
            "Place your PDF there or pass --pdf <path> explicitly."
        )

    if len(pdfs) == 1:
        return pdfs[0]

    # Multiple PDFs — report all and use the first alphabetically
    names = "\n  - ".join(str(p) for p in sorted(pdfs))
    print(f"\n[INFO] Multiple PDFs detected:\n  - {names}")
    chosen = sorted(pdfs)[0]
    print(f"[INFO] Using: {chosen}\n")
    return chosen


def _separator(char: str = "-", width: int = 60) -> str:
    return char * width


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse a PDF using PyPDFLoader and print a summary."
    )
    parser.add_argument(
        "--pdf",
        type=str,
        default=None,
        help="Optional explicit path to a PDF file. "
             "If omitted, the script auto-detects the PDF in the project root.",
    )
    args = parser.parse_args()

    # ── Locate PDF ─────────────────────────────────────────────────────────────
    if args.pdf:
        pdf_path = Path(args.pdf).resolve()
    else:
        pdf_path = _find_pdf_in_project(PROJECT_ROOT)

    print(_separator())
    print("PDF found:")
    print(f"  {pdf_path}")
    print(_separator())

    # ── Parse ──────────────────────────────────────────────────────────────────
    print("\nParsing PDF …\n")
    try:
        documents = load_pdf(str(pdf_path))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    print("✅  Successfully parsed PDF.")
    print(f"    Pages extracted: {len(documents)}")

    # ── First document summary ─────────────────────────────────────────────────
    first_doc = documents[0]

    print("\nFirst page metadata:")
    print(json.dumps(first_doc.metadata, indent=4, default=str))

    preview_text = first_doc.page_content.strip()[:500]
    print("\nText preview (first 500 characters):")
    print(_separator("."))
    print(preview_text)
    print(_separator("."))
    print()


if __name__ == "__main__":
    main()
