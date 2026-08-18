"""
test_chunker.py
---------------
Unit and integration tests for app/ingestion/chunker.py.

Tests are scoped exclusively to chunking logic.
No embeddings, vector store, or retrieval is tested here.

Run with:
    python -m pytest tests/test_chunker.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.ingestion.chunker import (
    build_splitter,
    chunk_documents,
)
from app.ingestion.cleaner import clean_documents
from app.ingestion.pdf_loader import load_pdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_ROOT / "data" / "raw" / "biomedicines-12-01543.pdf"


# ── Module-level fixtures ─────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def cleaned_docs() -> list[Document]:
    """Load and clean the real PDF once for the entire module."""
    raw = load_pdf(str(PDF_PATH))
    return clean_documents(raw)


@pytest.fixture(scope="module")
def chunks(cleaned_docs: list[Document]) -> list[Document]:
    """Chunk all cleaned documents once for the entire module."""
    return chunk_documents(cleaned_docs)


# ── build_splitter() ──────────────────────────────────────────────────────────

class TestBuildSplitter:
    def test_returns_correct_type(self):
        splitter = build_splitter()
        assert isinstance(splitter, RecursiveCharacterTextSplitter)

    def test_default_chunk_size(self):
        splitter = build_splitter()
        assert splitter._chunk_size == settings.DEFAULT_CHUNK_SIZE

    def test_default_chunk_overlap(self):
        splitter = build_splitter()
        assert splitter._chunk_overlap == settings.DEFAULT_CHUNK_OVERLAP

    def test_custom_chunk_size(self):
        splitter = build_splitter(chunk_size=500)
        assert splitter._chunk_size == 500

    def test_custom_chunk_overlap(self):
        splitter = build_splitter(chunk_size=600, chunk_overlap=100)
        assert splitter._chunk_overlap == 100

    def test_raises_on_zero_chunk_size(self):
        with pytest.raises(ValueError, match="chunk_size"):
            build_splitter(chunk_size=0)

    def test_raises_on_negative_chunk_size(self):
        with pytest.raises(ValueError, match="chunk_size"):
            build_splitter(chunk_size=-100)

    def test_raises_when_overlap_exceeds_size(self):
        with pytest.raises(ValueError, match="chunk_overlap"):
            build_splitter(chunk_size=200, chunk_overlap=200)

    def test_raises_when_overlap_larger_than_size(self):
        with pytest.raises(ValueError, match="chunk_overlap"):
            build_splitter(chunk_size=200, chunk_overlap=300)


# ── chunk_documents() — input validation ─────────────────────────────────────

class TestChunkDocumentsValidation:
    def test_raises_on_empty_list(self):
        with pytest.raises(ValueError, match="empty"):
            chunk_documents([])

    def test_raises_on_invalid_chunk_size(self):
        doc = Document(page_content="Some content.", metadata={"source": "t.pdf", "page": 0})
        with pytest.raises(ValueError):
            chunk_documents([doc], chunk_size=0)

    def test_raises_when_overlap_exceeds_size(self):
        doc = Document(page_content="Some content.", metadata={"source": "t.pdf", "page": 0})
        with pytest.raises(ValueError):
            chunk_documents([doc], chunk_size=100, chunk_overlap=100)


# ── chunk_documents() — return type and structure ─────────────────────────────

class TestChunkDocumentsStructure:
    def test_returns_list(self, chunks):
        assert isinstance(chunks, list)

    def test_list_is_non_empty(self, chunks):
        assert len(chunks) > 0

    def test_all_items_are_documents(self, chunks):
        for chunk in chunks:
            assert isinstance(chunk, Document)

    def test_more_chunks_than_pages(self, cleaned_docs, chunks):
        """Chunking must produce more items than the source page count."""
        assert len(chunks) > len(cleaned_docs)

    def test_expected_chunk_count_range(self, chunks):
        """For this 22-page biomedical paper, expect 100-200 chunks."""
        assert 80 <= len(chunks) <= 300, (
            f"Unexpected chunk count: {len(chunks)}. "
            "Check chunk_size / chunk_overlap parameters."
        )


# ── Chunk size constraints ────────────────────────────────────────────────────

class TestChunkSizeConstraints:
    def test_no_chunk_exceeds_max_size(self, chunks):
        """No chunk must exceed chunk_size + chunk_overlap (hard ceiling)."""
        ceiling = settings.DEFAULT_CHUNK_SIZE + settings.DEFAULT_CHUNK_OVERLAP
        oversized = [
            (i, len(c.page_content))
            for i, c in enumerate(chunks)
            if len(c.page_content) > ceiling
        ]
        assert not oversized, (
            f"{len(oversized)} chunks exceed size limit {ceiling}: "
            f"{oversized[:3]}"
        )

    def test_chunks_are_not_empty(self, chunks):
        for i, chunk in enumerate(chunks):
            assert chunk.page_content.strip(), f"Chunk {i} is empty."

    def test_short_doc_produces_single_chunk(self):
        """A document shorter than chunk_size must produce exactly one chunk."""
        short = Document(
            page_content="This is a short paragraph about fibromyalgia.",
            metadata={"source": "test.pdf", "page": 0},
        )
        result = chunk_documents([short])
        assert len(result) == 1

    def test_long_doc_produces_multiple_chunks(self):
        """A document longer than chunk_size must produce more than one chunk."""
        long_text = "Fibromyalgia is a chronic pain syndrome. " * 60  # ~2500 chars
        doc = Document(
            page_content=long_text,
            metadata={"source": "test.pdf", "page": 0},
        )
        result = chunk_documents([doc])
        assert len(result) > 1


# ── Metadata preservation and enrichment ─────────────────────────────────────

class TestChunkMetadata:
    def test_source_preserved_on_all_chunks(self, chunks):
        for i, chunk in enumerate(chunks):
            assert "source" in chunk.metadata, f"Chunk {i} missing 'source'."

    def test_page_preserved_on_all_chunks(self, chunks):
        for i, chunk in enumerate(chunks):
            assert "page" in chunk.metadata, f"Chunk {i} missing 'page'."

    def test_chunk_index_present_on_all_chunks(self, chunks):
        for i, chunk in enumerate(chunks):
            assert "chunk_index" in chunk.metadata, (
                f"Chunk {i} missing 'chunk_index'."
            )

    def test_chunk_total_present_on_all_chunks(self, chunks):
        for i, chunk in enumerate(chunks):
            assert "chunk_total" in chunk.metadata, (
                f"Chunk {i} missing 'chunk_total'."
            )

    def test_chunk_index_is_sequential(self, chunks):
        indices = [c.metadata["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks))), (
            "chunk_index values are not sequential starting from 0."
        )

    def test_chunk_total_is_consistent(self, chunks):
        totals = {c.metadata["chunk_total"] for c in chunks}
        assert len(totals) == 1, (
            f"chunk_total is not consistent across chunks: {totals}"
        )
        assert totals.pop() == len(chunks)

    def test_chunk_index_is_integer(self, chunks):
        for chunk in chunks:
            assert isinstance(chunk.metadata["chunk_index"], int)

    def test_chunk_total_is_integer(self, chunks):
        for chunk in chunks:
            assert isinstance(chunk.metadata["chunk_total"], int)

    def test_source_value_contains_pdf(self, chunks):
        for chunk in chunks:
            assert chunk.metadata["source"].endswith(".pdf"), (
                f"source does not end with .pdf: {chunk.metadata['source']}"
            )

    def test_page_values_are_integers(self, chunks):
        for chunk in chunks:
            assert isinstance(chunk.metadata["page"], int)

    def test_metadata_preserved_from_source(self, cleaned_docs, chunks):
        """Source pages' metadata must appear on their child chunks."""
        # Collect all (source, page) pairs from cleaned docs
        source_pairs = {
            (d.metadata["source"], d.metadata["page"]) for d in cleaned_docs
        }
        for chunk in chunks:
            pair = (chunk.metadata["source"], chunk.metadata["page"])
            assert pair in source_pairs, (
                f"Chunk has unknown (source, page): {pair}"
            )


# ── Content integrity ─────────────────────────────────────────────────────────

class TestChunkContentIntegrity:
    def test_key_medical_terms_in_chunks(self, chunks):
        all_text = " ".join(c.page_content for c in chunks)
        for term in ["fibromyalgia", "central sensitization", "serotonin", "treatment"]:
            assert term.lower() in all_text.lower(), (
                f"Key term '{term}' missing from all chunks."
            )

    def test_no_chunk_is_whitespace_only(self, chunks):
        for i, chunk in enumerate(chunks):
            assert chunk.page_content.strip(), f"Chunk {i} is whitespace-only."

    def test_chunks_cover_all_pages(self, cleaned_docs, chunks):
        """Every source page must have at least one corresponding chunk."""
        chunked_pages = {c.metadata["page"] for c in chunks}
        source_pages  = {d.metadata["page"] for d in cleaned_docs}
        missing = source_pages - chunked_pages
        assert not missing, f"Pages with no chunks: {missing}"

    def test_custom_parameters_produce_different_chunks(self, cleaned_docs):
        """Different chunk_size should produce a different number of chunks."""
        small = chunk_documents(cleaned_docs, chunk_size=400, chunk_overlap=80)
        large = chunk_documents(cleaned_docs, chunk_size=1200, chunk_overlap=200)
        assert len(small) > len(large), (
            "Smaller chunk_size should produce more chunks."
        )
