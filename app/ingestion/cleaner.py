"""
cleaner.py
----------
Rule-based text cleaner for the RAG pipeline.

Cleans LangChain Document objects produced by PyPDFLoader using six targeted
operations derived from direct inspection of the PDF's actual noise patterns.

All operations are deterministic, testable, and scoped exclusively to the
noise found in this document class (academic biomedical journal articles).

Pipeline position:
    PDF -> PyPDFLoader -> [raw Documents] -> clean_documents() -> [clean Documents]

Operations applied (in order):
    1. Remove per-page running journal headers
    2. Remove duplicate "FOR PEER REVIEW" watermark blocks
    3. Strip publisher sidebar metadata from page 0
    4. Rejoin hyphenated line breaks
    5. Remove inline citation references
    6. Fix space-separated characters (PDF column extraction artifact)
    7. Normalize whitespace
"""

from __future__ import annotations

import re
from copy import deepcopy

from langchain_core.documents import Document


# ── 1. Running header removal ─────────────────────────────────────────────────

def remove_running_headers(text: str) -> str:
    """Remove per-page journal running headers.

    Pattern found on pages 1-21:
        'Biomedicines 2024, 12, 1543  2 of 22'

    These headers are meaningless for retrieval and pollute every page's
    embedding with identical journal-metadata tokens.
    """
    return re.sub(
        r"Biomedicines \d{4},\s*\d+,\s*\d+\s+\d+ of \d+\n?",
        "",
        text,
    )


# ── 2. Peer-review duplicate block removal ────────────────────────────────────

def remove_peer_review_blocks(text: str) -> str:
    """Remove duplicate 'FOR PEER REVIEW' watermark blocks.

    Pages 1, 4, and 8 contain the same paragraph content twice: once in clean
    form and once as a peer-review watermark overlay (containing ligature
    characters and the header 'Biomedicines YYYY, N, x FOR PEER REVIEW').

    Removal strategy:
        - Match from the peer-review header through its trailing Figure caption.
        - The immediately following clean Figure caption is preserved.

    Before:
        [clean content]
        Biomedicines 2024, 12, x FOR PEER REVIEW 2 of 22
        [duplicate text with ligatures]
        Figure 1. Caption with ﬁgure ligatures.     <- REMOVED
        Figure 1. Clean caption.                     <- KEPT

    After:
        [clean content]
        Figure 1. Clean caption.
    """
    return re.sub(
        r"Biomedicines \d{4},\s*\d+,\s*x FOR PEER REVIEW \d+ of \d+"
        r".*?"
        r"Figure \d+\.[^\n]+\n?",
        "",
        text,
        flags=re.DOTALL,
    )


# ── 3. Page-0 sidebar stripping ───────────────────────────────────────────────

def strip_page0_sidebar(text: str, page: int) -> str:
    """Strip the publisher sidebar metadata block from page 0.

    Page 0's left-column sidebar contains: citation info, DOI, Academic Editor,
    submission/revision/acceptance/publication dates, copyright statement, and
    Creative Commons license URL. None of this is article content.

    The actual content begins after the section marker 'biomedicines\\nReview\\n',
    which precedes the article title.
    """
    if page != 0:
        return text

    # Primary strategy: strip up to and including the 'Review' section marker
    marker = re.search(r"\nbiomedicines\nReview\n", text)
    if marker:
        return text[marker.end():]

    # Fallback: strip the known citation/metadata prefix up to the title
    text = re.sub(
        r"^Citation:.*?(?=Fibromyalgia|Abstract)",
        "",
        text,
        flags=re.DOTALL,
    )
    return text


# ── 4. Hyphenated line break rejoining ────────────────────────────────────────

def rejoin_hyphenated_words(text: str) -> str:
    """Rejoin words broken by end-of-line hyphenation.

    PDF column layout splits long words across lines with a hyphen, e.g.:
        'periph-\\neral'        -> 'peripheral'
        'muscu-\\nloskeletal'   -> 'musculoskeletal'
        'neuro-\\ntransmitter'  -> 'neurotransmitter'

    Only rejoins when both sides of the hyphen are word characters,
    preventing interference with legitimate list hyphens or em-dashes.
    """
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)


# ── 5. Inline citation removal ────────────────────────────────────────────────

def remove_inline_citations(text: str) -> str:
    """Remove inline citation and database-link references.

    Numeric brackets (159 instances found in this PDF):
        [1]  [12]  [12,45]  [12,45,48]  [130-133]  [130-133]

    Database tags in the references section (225 tags on pages 15-21):
        [CrossRef]  [PubMed]  [Google Scholar]

    These add noise to semantic embeddings without contributing
    retrievable meaning.
    """
    # Numeric citations: single [1], comma-separated [1,2,3],
    # and range variants using hyphen or en-dash [130–133]
    text = re.sub(r"\[\d+(?:[,\u2013\-]\d+)*\]", "", text)

    # Database link tags in the references section
    text = re.sub(r"\[CrossRef\]|\[PubMed\]|\[Google Scholar\]", "", text)

    return text


# ── 6. Spaced-character artifact fix ─────────────────────────────────────────

def fix_spaced_characters(text: str) -> str:
    """Collapse space-separated single characters back into words.

    PDF two-column extraction occasionally produces spaced-out characters, e.g.:
        'd i t i o n'   -> 'dition'
        'c o m p a r e d' -> 'compared'

    Targets sequences of 4 or more single alphabetic characters each
    separated by exactly one space. Only acts on isolated sequences
    (not preceded or followed by another letter).
    """
    return re.sub(
        r"(?<![a-zA-Z])([a-zA-Z](?: [a-zA-Z]){3,})(?![a-zA-Z])",
        lambda m: m.group(0).replace(" ", ""),
        text,
    )


# ── 7. Whitespace normalization ───────────────────────────────────────────────

def normalize_whitespace(text: str) -> str:
    """Normalize residual whitespace artifacts.

    - Replace non-breaking spaces (U+00A0) with regular spaces.
    - Collapse two or more consecutive spaces (excluding newlines) into one.
    - Strip trailing spaces from every line.
    - Strip leading/trailing whitespace from the full document.
    """
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[^\S\n]{2,}", " ", text)
    text = re.sub(r" +\n", "\n", text)
    return text.strip()


# ── Public API ────────────────────────────────────────────────────────────────

def clean_text(text: str, page: int = -1) -> str:
    """Apply all seven cleaning steps to a raw text string.

    Args:
        text: Raw ``page_content`` extracted by PyPDFLoader.
        page: Zero-based page index (required for page-0 sidebar stripping;
              pass -1 if the page number is unknown).

    Returns:
        Cleaned text string. May be empty if the page contained only noise.
    """
    text = remove_running_headers(text)
    text = remove_peer_review_blocks(text)
    text = strip_page0_sidebar(text, page=page)
    text = rejoin_hyphenated_words(text)
    text = remove_inline_citations(text)
    text = fix_spaced_characters(text)
    text = normalize_whitespace(text)
    return text


def clean_documents(documents: list[Document]) -> list[Document]:
    """Clean a list of LangChain Document objects in-place logically.

    Creates new Document objects with cleaned ``page_content``.
    All original metadata is deep-copied and preserved unchanged.
    Source Documents are **never mutated**.

    Documents whose ``page_content`` becomes empty after cleaning are
    silently dropped (e.g., pages that contained only headers/figures).

    Args:
        documents: Non-empty list of Documents produced by PyPDFLoader.

    Returns:
        New list of Documents with cleaned text, in the same page order.

    Raises:
        ValueError: If ``documents`` is empty.
    """
    if not documents:
        raise ValueError(
            "documents list is empty. Pass the output of load_pdf() directly."
        )

    cleaned: list[Document] = []
    for doc in documents:
        page = doc.metadata.get("page", -1)
        cleaned_text = clean_text(doc.page_content, page=page)
        if not cleaned_text:
            # Page contained only noise (e.g., a figure-only page)
            continue
        cleaned.append(
            Document(
                page_content=cleaned_text,
                metadata=deepcopy(doc.metadata),
            )
        )
    return cleaned
