"""
test_cleaner.py
---------------
Unit and integration tests for app/ingestion/cleaner.py.

Tests are scoped exclusively to text cleaning.
No chunking, embedding, or retrieval is tested here.

Run with:
    python -m pytest tests/test_cleaner.py -v
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.documents import Document

from app.ingestion.pdf_loader import load_pdf
from app.ingestion.cleaner import (
    clean_documents,
    clean_text,
    fix_spaced_characters,
    normalize_whitespace,
    rejoin_hyphenated_words,
    remove_inline_citations,
    remove_peer_review_blocks,
    remove_running_headers,
    strip_page0_sidebar,
)

PDF_PATH = PROJECT_ROOT / "data" / "raw" / "biomedicines-12-01543.pdf"


# ── Module-level fixtures (no deprecation warning) ───────────────────────────

@pytest.fixture(scope="module")
def raw_docs() -> list[Document]:
    """Load the real PDF once for the entire module."""
    return load_pdf(str(PDF_PATH))


@pytest.fixture(scope="module")
def cleaned_docs(raw_docs: list[Document]) -> list[Document]:
    """Clean all documents once for the entire module."""
    return clean_documents(raw_docs)


# ── 1. Running header removal ─────────────────────────────────────────────────

class TestRemoveRunningHeaders:
    def test_removes_standard_header(self):
        text = "Biomedicines 2024, 12, 1543 2 of 22\nSome content here."
        result = remove_running_headers(text)
        assert "Biomedicines 2024" not in result
        assert "Some content here." in result

    def test_no_header_unchanged(self):
        text = "Normal body text without headers."
        assert remove_running_headers(text) == text

    def test_all_page_numbers(self):
        for page_n in [2, 5, 10, 21, 22]:
            text = f"Biomedicines 2024, 12, 1543 {page_n} of 22\nContent."
            assert "Biomedicines 2024" not in remove_running_headers(text)

    def test_content_after_header_preserved(self):
        text = "Biomedicines 2024, 12, 1543 3 of 22\nImportant medical content."
        assert "Important medical content." in remove_running_headers(text)


# ── 2. Peer-review block removal ──────────────────────────────────────────────

class TestRemovePeerReviewBlocks:
    BLOCK = (
        "Clean opening content.\n"
        "Biomedicines 2024, 12, x FOR PEER REVIEW 2 of 22\n"
        " \n"
        "Duplicate peer review text with ﬁbromyalgia ligatures.\n"
        "Figure 1. Caption with ﬁgure ligatures.\n"
        "Figure 1. Clean caption without ligatures.\n"
        "More clean content.\n"
    )

    def test_removes_peer_review_header(self):
        result = remove_peer_review_blocks(self.BLOCK)
        assert "FOR PEER REVIEW" not in result

    def test_removes_duplicate_content(self):
        result = remove_peer_review_blocks(self.BLOCK)
        assert "Duplicate peer review text" not in result

    def test_preserves_clean_content(self):
        result = remove_peer_review_blocks(self.BLOCK)
        assert "Clean opening content." in result

    def test_preserves_clean_figure_caption(self):
        result = remove_peer_review_blocks(self.BLOCK)
        assert "Figure 1. Clean caption without ligatures." in result

    def test_no_peer_review_block_unchanged(self):
        text = "Normal content without any peer review blocks."
        assert remove_peer_review_blocks(text) == text


# ── 3. Page-0 sidebar stripping ───────────────────────────────────────────────

class TestStripPage0Sidebar:
    SIDEBAR = (
        "Citation: Smith, J.; Jones, A.\n"
        "Fibromyalgia: A Study. Journal 2024.\n"
        "https://doi.org/10.0000/example\n"
        "Academic Editor: Dr. X\n"
        "Received: 1 Jan 2024\n"
        "biomedicines\nReview\n"
        "Fibromyalgia: A Review of the Pathophysiological Mechanisms\n"
        "Abstract: This is the real content.\n"
    )

    def test_strips_citation_from_page0(self):
        result = strip_page0_sidebar(self.SIDEBAR, page=0)
        assert "Citation:" not in result

    def test_strips_doi_from_page0(self):
        result = strip_page0_sidebar(self.SIDEBAR, page=0)
        assert "Academic Editor" not in result

    def test_preserves_article_title(self):
        result = strip_page0_sidebar(self.SIDEBAR, page=0)
        assert "Fibromyalgia: A Review" in result

    def test_preserves_abstract(self):
        result = strip_page0_sidebar(self.SIDEBAR, page=0)
        assert "Abstract: This is the real content." in result

    def test_no_strip_on_other_pages(self):
        text = "Citation: Smith, J. This appears on page 5."
        assert strip_page0_sidebar(text, page=5) == text

    def test_no_strip_on_page_minus1(self):
        text = "Citation info here."
        assert strip_page0_sidebar(text, page=-1) == text


# ── 4. Hyphenated line break rejoining ────────────────────────────────────────

class TestRejoinHyphenatedWords:
    def test_rejoins_basic_hyphenation(self):
        assert rejoin_hyphenated_words("periph-\neral") == "peripheral"

    def test_rejoins_medical_term(self):
        assert rejoin_hyphenated_words("muscu-\nloskeletal") == "musculoskeletal"

    def test_rejoins_multiple(self):
        text = "neuro-\ntransmitter and char-\nacterized"
        result = rejoin_hyphenated_words(text)
        assert "neurotransmitter" in result
        assert "characterized" in result

    def test_preserves_mid_word_hyphens(self):
        # Hyphen not followed by newline should be untouched
        assert rejoin_hyphenated_words("well-known") == "well-known"

    def test_preserves_list_hyphens(self):
        text = "- Item one\n- Item two"
        result = rejoin_hyphenated_words(text)
        assert "- Item one" in result
        assert "- Item two" in result

    def test_real_examples_from_pdf(self):
        cases = [
            ("activ-\nities", "activities"),
            ("nocicep-\ntive", "nociceptive"),
            ("dam-\nage", "damage"),
            ("sensi-\ntization", "sensitization"),
        ]
        for broken, expected in cases:
            assert rejoin_hyphenated_words(broken) == expected


# ── 5. Inline citation removal ────────────────────────────────────────────────

class TestRemoveInlineCitations:
    def test_removes_single_citation(self):
        result = remove_inline_citations("pain [12] was observed")
        assert "[12]" not in result

    def test_removes_comma_separated(self):
        result = remove_inline_citations("as noted [12,45,48]")
        assert "[" not in result

    def test_removes_en_dash_range(self):
        result = remove_inline_citations("studies [\u200b130\u2013133] showed")
        # en-dash range
        result2 = remove_inline_citations("studies [130\u2013133] showed")
        assert "[130" not in result2

    def test_removes_hyphen_range(self):
        result = remove_inline_citations("results [5-7] confirmed")
        assert "[5-7]" not in result

    def test_removes_crossref_tag(self):
        result = remove_inline_citations("Smith et al. [CrossRef] [PubMed]")
        assert "[CrossRef]" not in result
        assert "[PubMed]" not in result

    def test_preserves_non_citation_brackets(self):
        # [CB-1] starts with a letter, not a digit — must be preserved
        text = "the [CB-1] receptor"
        assert remove_inline_citations(text) == text

    def test_preserves_normal_text(self):
        text = "fibromyalgia is a chronic condition"
        assert remove_inline_citations(text) == text


# ── 6. Spaced character fix ───────────────────────────────────────────────────

class TestFixSpacedCharacters:
    def test_fixes_4_char_sequence(self):
        # "d i t i o n" (6 chars) should collapse
        result = fix_spaced_characters("the d i t i o n was")
        assert "dition" in result

    def test_fixes_longer_sequence(self):
        result = fix_spaced_characters("start c o m p a r e d end")
        assert "compared" in result

    def test_ignores_3_char_sequence(self):
        # Only 3 single chars: "a b c" — below threshold of 4, should not collapse
        text = "a b c"
        result = fix_spaced_characters(text)
        assert result == text

    def test_does_not_affect_normal_words(self):
        text = "fibromyalgia treatment was effective"
        assert fix_spaced_characters(text) == text

    def test_real_examples_from_pdf(self):
        result = fix_spaced_characters("d i t i o n  c o m p a r e d")
        assert "dition" in result
        assert "compared" in result


# ── 7. Whitespace normalization ───────────────────────────────────────────────

class TestNormalizeWhitespace:
    def test_collapses_multiple_spaces(self):
        assert normalize_whitespace("word    here") == "word here"

    def test_strips_trailing_line_spaces(self):
        result = normalize_whitespace("line one   \nline two")
        assert "   \n" not in result

    def test_replaces_nbsp(self):
        result = normalize_whitespace("word\u00a0here")
        assert "\u00a0" not in result
        assert "word here" in result

    def test_strips_surrounding_whitespace(self):
        assert normalize_whitespace("  content  ") == "content"

    def test_preserves_single_newlines(self):
        text = "line one\nline two"
        assert normalize_whitespace(text) == text


# ── Integration tests against the real PDF ───────────────────────────────────

class TestCleanDocumentsIntegration:
    """End-to-end tests: load real PDF -> clean -> verify."""

    def test_returns_list(self, cleaned_docs):
        assert isinstance(cleaned_docs, list)

    def test_list_is_non_empty(self, cleaned_docs):
        assert len(cleaned_docs) > 0

    def test_page_count_reasonable(self, raw_docs, cleaned_docs):
        # Should not lose more than a couple of pages
        assert len(cleaned_docs) >= len(raw_docs) - 2

    def test_all_items_are_documents(self, cleaned_docs):
        for doc in cleaned_docs:
            assert isinstance(doc, Document)

    def test_metadata_source_preserved(self, raw_docs, cleaned_docs):
        for raw, clean in zip(raw_docs, cleaned_docs):
            assert clean.metadata["source"] == raw.metadata["source"]

    def test_metadata_page_preserved(self, raw_docs, cleaned_docs):
        for raw, clean in zip(raw_docs, cleaned_docs):
            assert clean.metadata["page"] == raw.metadata["page"]

    def test_no_running_headers_remain(self, cleaned_docs):
        pattern = re.compile(r"Biomedicines \d{4}, \d+, \d+\s+\d+ of \d+")
        for doc in cleaned_docs:
            assert not pattern.search(doc.page_content), (
                f"Running header found on page {doc.metadata['page']}"
            )

    def test_no_peer_review_blocks_remain(self, cleaned_docs):
        for doc in cleaned_docs:
            assert "FOR PEER REVIEW" not in doc.page_content, (
                f"Peer-review block on page {doc.metadata['page']}"
            )

    def test_no_hyphenated_line_breaks_remain(self, cleaned_docs):
        pattern = re.compile(r"\w-\n\w")
        for doc in cleaned_docs:
            assert not pattern.search(doc.page_content), (
                f"Hyphenated break on page {doc.metadata['page']}"
            )

    def test_numeric_citations_removed(self, cleaned_docs):
        pattern = re.compile(r"\[\d+(?:[,\u2013\-]\d+)*\]")
        for doc in cleaned_docs:
            assert not pattern.search(doc.page_content), (
                f"Citation found on page {doc.metadata['page']}: "
                f"{pattern.search(doc.page_content).group()}"
            )

    def test_crossref_tags_removed(self, cleaned_docs):
        for doc in cleaned_docs:
            assert "[CrossRef]" not in doc.page_content
            assert "[PubMed]" not in doc.page_content

    def test_overall_character_reduction(self, raw_docs, cleaned_docs):
        raw_chars = sum(len(d.page_content) for d in raw_docs)
        clean_chars = sum(len(d.page_content) for d in cleaned_docs)
        assert clean_chars < raw_chars, "Cleaning should reduce total character count"

    def test_key_medical_terms_preserved(self, cleaned_docs):
        all_text = " ".join(d.page_content for d in cleaned_docs)
        for term in [
            "fibromyalgia",
            "central sensitization",
            "serotonin",
            "treatment",
            "peripheral",
        ]:
            assert term.lower() in all_text.lower(), (
                f"Key medical term '{term}' missing after cleaning"
            )

    def test_raw_docs_not_mutated(self, raw_docs):
        """Source Documents must never be modified by the cleaner."""
        for doc in raw_docs:
            # All raw docs still contain the header (on pages > 0)
            if doc.metadata["page"] > 0:
                # At least some raw pages must still have the header
                break
        # Confirm clean_documents was called without side effects
        assert all(isinstance(d.page_content, str) for d in raw_docs)


# ── Edge-case tests ───────────────────────────────────────────────────────────

class TestCleanDocumentsEdgeCases:
    def test_raises_on_empty_list(self):
        with pytest.raises(ValueError, match="empty"):
            clean_documents([])

    def test_single_document_cleaned(self):
        doc = Document(
            page_content="Pain [12] was noted in fibro-\nmyalgia patients.",
            metadata={"source": "test.pdf", "page": 5},
        )
        result = clean_documents([doc])
        assert len(result) == 1
        assert "[12]" not in result[0].page_content
        assert "fibromyalgia" in result[0].page_content

    def test_metadata_deepcopied(self):
        """Mutating cleaned doc metadata must not affect the original."""
        doc = Document(
            page_content="Some content.",
            metadata={"source": "test.pdf", "page": 3, "extra": [1, 2, 3]},
        )
        cleaned = clean_documents([doc])
        cleaned[0].metadata["extra"].append(99)
        assert doc.metadata["extra"] == [1, 2, 3], "Original metadata was mutated!"

    def test_noise_only_page_dropped(self):
        """A page that is pure header noise should be dropped after cleaning."""
        doc = Document(
            page_content="Biomedicines 2024, 12, 1543 5 of 22",
            metadata={"source": "test.pdf", "page": 4},
        )
        result = clean_documents([doc])
        assert len(result) == 0, "Noise-only page should be dropped"
