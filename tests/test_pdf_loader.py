"""
test_pdf_loader.py
------------------
Unit tests for app/ingestion/pdf_loader.py.

Tests are scoped exclusively to PDF loading.  No chunking, embedding, or
retrieval logic is tested here.

Run with:
    python -m pytest tests/test_pdf_loader.py -v
"""

from __future__ import annotations

import sys
import os
from pathlib import Path

import pytest

# ── Make the project root importable regardless of where pytest is invoked ──
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.documents import Document
from app.ingestion.pdf_loader import load_pdf


# ── Helpers ──────────────────────────────────────────────────────────────────

def _locate_pdf() -> Path:
    """Return the first .pdf found inside the project root (non-recursive scan)."""
    for candidate in PROJECT_ROOT.iterdir():
        if candidate.is_file() and candidate.suffix.lower() == ".pdf":
            return candidate
    pytest.skip("No PDF file found in the project root — skipping PDF tests.", allow_module_level=True)


PDF_PATH: Path = _locate_pdf()


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestPdfExists:
    """File-system sanity checks."""

    def test_pdf_file_exists(self):
        """The PDF file must exist on disk before loading."""
        assert PDF_PATH.exists(), f"PDF not found: {PDF_PATH}"

    def test_pdf_is_a_regular_file(self):
        """The PDF path must resolve to a regular file, not a directory."""
        assert PDF_PATH.is_file()

    def test_pdf_has_correct_extension(self):
        """The file must have a .pdf extension (case-insensitive)."""
        assert PDF_PATH.suffix.lower() == ".pdf"


class TestPdfLoading:
    """Functional tests for load_pdf()."""

    @pytest.fixture(scope="class")
    @classmethod
    def documents(cls) -> list[Document]:
        """Load the PDF once per test class and share the result."""
        return load_pdf(str(PDF_PATH))

    def test_load_returns_list(self, documents):
        """load_pdf() must return a list."""
        assert isinstance(documents, list), (
            f"Expected list, got {type(documents).__name__}"
        )

    def test_list_is_non_empty(self, documents):
        """The returned list must contain at least one document."""
        assert len(documents) > 0, "load_pdf() returned an empty list."

    def test_all_items_are_documents(self, documents):
        """Every item in the list must be a LangChain Document."""
        for idx, doc in enumerate(documents):
            assert isinstance(doc, Document), (
                f"Item at index {idx} is {type(doc).__name__}, not Document."
            )

    def test_documents_contain_text(self, documents):
        """At least one document must have non-empty page_content."""
        non_empty = [doc for doc in documents if doc.page_content.strip()]
        assert len(non_empty) > 0, (
            "All documents have empty page_content. "
            "The PDF may be image-only or scanned without OCR."
        )

    def test_documents_contain_metadata(self, documents):
        """Every document must have a non-empty metadata dict."""
        for idx, doc in enumerate(documents):
            assert isinstance(doc.metadata, dict), (
                f"Document {idx}: metadata is not a dict."
            )
            assert len(doc.metadata) > 0, (
                f"Document {idx}: metadata dict is empty."
            )

    def test_metadata_contains_source(self, documents):
        """Every document's metadata must include a 'source' key."""
        for idx, doc in enumerate(documents):
            assert "source" in doc.metadata, (
                f"Document {idx}: 'source' key missing from metadata."
            )

    def test_metadata_contains_page(self, documents):
        """Every document's metadata must include a 'page' key."""
        for idx, doc in enumerate(documents):
            assert "page" in doc.metadata, (
                f"Document {idx}: 'page' key missing from metadata."
            )

    def test_page_values_are_integers(self, documents):
        """The 'page' metadata value must be an integer."""
        for idx, doc in enumerate(documents):
            page = doc.metadata.get("page")
            assert isinstance(page, int), (
                f"Document {idx}: 'page' is {type(page).__name__}, expected int."
            )

    def test_page_values_are_sequential(self, documents):
        """Pages should start at 0 and increase monotonically."""
        pages = [doc.metadata["page"] for doc in documents]
        assert pages[0] == 0, f"First page index is {pages[0]}, expected 0."
        for i in range(1, len(pages)):
            assert pages[i] == pages[i - 1] + 1, (
                f"Non-sequential page indices: {pages[i - 1]} → {pages[i]}."
            )


class TestPdfLoaderErrorHandling:
    """Tests for the validation logic inside load_pdf()."""

    def test_raises_file_not_found_for_missing_path(self):
        """A path that does not exist must raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_pdf("/nonexistent/path/to/file.pdf")

    def test_raises_value_error_for_non_pdf_extension(self, tmp_path):
        """A file with the wrong extension must raise ValueError."""
        fake_txt = tmp_path / "document.txt"
        fake_txt.write_text("not a pdf")
        with pytest.raises(ValueError):
            load_pdf(str(fake_txt))

    def test_raises_value_error_for_directory(self, tmp_path):
        """Passing a directory path (no .pdf extension) must raise ValueError."""
        with pytest.raises((ValueError, FileNotFoundError)):
            load_pdf(str(tmp_path))
