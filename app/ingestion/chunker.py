"""
chunker.py
----------
Text chunking module for the RAG pipeline.

Splits cleaned LangChain Document objects into smaller, overlapping chunks
using LangChain's RecursiveCharacterTextSplitter.

Parameters tuned for this document type (dense biomedical academic prose):
    chunk_size    = 800  chars  (~200 tokens)
    chunk_overlap = 150  chars  (~1-2 sentences of carry-over context)
    separators    = ["\\n\\n", "\\n", ". ", " ", ""]

Pipeline position:
    clean_documents() -> [clean Documents]
                      -> chunk_documents()
                      -> [chunk Documents]
                      -> Embeddings  (next stage)

Each output chunk is a LangChain Document with enriched metadata:
    source       - path to the original PDF (inherited)
    page         - zero-based page index of the source page (inherited)
    chunk_index  - sequential index of this chunk across all pages (added)
    chunk_total  - total number of chunks produced (added)
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings

# ── Default chunking parameters ───────────────────────────────────────────────
# Tuned for dense biomedical prose (academic journal articles).
# Revisit if switching to a different document domain or embedding model.
DEFAULT_SEPARATORS    = ["\n\n", "\n", ". ", " ", ""]


def build_splitter(
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    separators: list[str] | None = None,
) -> RecursiveCharacterTextSplitter:
    """Build and return a configured RecursiveCharacterTextSplitter.

    The splitter tries each separator in order, falling back to the next
    when a split at that boundary would exceed ``chunk_size``.
    Priority order: paragraph break -> line break -> sentence end -> word -> char.

    Args:
        chunk_size:    Maximum number of characters per chunk. Default: 800.
        chunk_overlap: Number of characters to carry over between consecutive
                       chunks to preserve cross-boundary context. Default: 150.
        separators:    Ordered list of split boundaries. Uses default biomedical
                       separators if not provided.

    Returns:
        A ready-to-use :class:`RecursiveCharacterTextSplitter` instance.

    Raises:
        ValueError: If ``chunk_size`` <= 0 or ``chunk_overlap`` >= ``chunk_size``.
    """
    chunk_size = chunk_size if chunk_size is not None else settings.DEFAULT_CHUNK_SIZE
    chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.DEFAULT_CHUNK_OVERLAP

    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than "
            f"chunk_size ({chunk_size})."
        )

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators or DEFAULT_SEPARATORS,
        length_function=len,
        is_separator_regex=False,
    )


def chunk_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    separators: list[str] | None = None,
) -> list[Document]:
    """Split a list of cleaned Documents into smaller, overlapping chunks.

    Each input Document (typically one PDF page) is split independently.
    The source metadata is preserved on every chunk, and two new metadata
    fields are added:
        - ``chunk_index``: global sequential index across all chunks (0-based).
        - ``chunk_total``: total number of chunks produced from all pages.

    Documents whose text is shorter than ``chunk_size`` are returned as a
    single chunk with no splitting applied.

    Args:
        documents:     Non-empty list of cleaned :class:`Document` objects,
                       typically the output of ``clean_documents()``.
        chunk_size:    Maximum characters per chunk. Default: 800.
        chunk_overlap: Characters of overlap between consecutive chunks.
                       Default: 150.
        separators:    Ordered list of split separators. Defaults to the
                       biomedical-tuned separator list.

    Returns:
        A flat list of :class:`Document` chunks in page order, each no
        larger than ``chunk_size`` characters (plus possible overlap).

    Raises:
        ValueError: If ``documents`` is empty, ``chunk_size`` <= 0, or
                    ``chunk_overlap`` >= ``chunk_size``.
    """
    if not documents:
        raise ValueError(
            "documents list is empty. "
            "Pass the output of clean_documents() directly."
        )

    splitter = build_splitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
    )

    # Split each page independently to avoid cross-page chunk merging
    all_chunks: list[Document] = []
    for doc in documents:
        page_chunks = splitter.split_documents([doc])
        all_chunks.extend(page_chunks)

    # Annotate every chunk with its global index and the total count
    total = len(all_chunks)
    for idx, chunk in enumerate(all_chunks):
        chunk.metadata["chunk_index"] = idx
        chunk.metadata["chunk_total"] = total

    return all_chunks
