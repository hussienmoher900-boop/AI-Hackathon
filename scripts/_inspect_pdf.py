"""Temporary script: dump full raw PDF text to a file for cleaning analysis."""
import sys
sys.path.insert(0, ".")
from app.ingestion.pdf_loader import load_pdf

if __name__ == "__main__":
    docs = load_pdf("data/raw/biomedicines-12-01543.pdf")

    with open("scripts/_pdf_dump.txt", "w", encoding="utf-8") as f:
        for doc in docs:
            page = doc.metadata["page"]
            f.write(f"=== PAGE {page} ===\n")
            f.write(repr(doc.page_content))
            f.write("\n\n")

    print(f"Done. {len(docs)} pages written to scripts/_pdf_dump.txt")
