"""
pdf_loader.py
-------------
PDF ingestion module for the RAG pipeline.

Loads a PDF file using LangChain's PyPDFLoader and returns a list of
LangChain Document objects — one per page — with the extracted text
and LangChain-provided metadata preserved exactly as returned by the loader.

This module is intentionally scoped to PDF loading only.
Chunking, embedding, and retrieval are handled in separate pipeline stages.
"""

from __future__ import annotations

import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_pdf(pdf_path: str) -> list[Document]:
    """Load a PDF file and return its pages as LangChain Document objects.

    Each returned Document corresponds to one page of the PDF. The ``page_content``
    field contains the raw extracted text for that page, and the ``metadata`` dict
    includes at least:

    * ``source`` — absolute path to the PDF file.
    * ``page``   — zero-based page index.

    Args:
        pdf_path: Absolute or relative path to the target PDF file.

    Returns:
        A non-empty list of :class:`langchain_core.documents.Document` objects,
        one per page.

    Raises:
        FileNotFoundError: If *pdf_path* does not point to an existing file.
        ValueError: If *pdf_path* does not have a ``.pdf`` extension.
        RuntimeError: If the PDF could not be loaded for any other reason
            (e.g. the file is corrupted or encrypted without a password).
    """
    resolved = Path(pdf_path).resolve()

    # ── Validate existence ────────────────────────────────────────────────────
    if not resolved.exists():
        raise FileNotFoundError(
            f"PDF file not found: {resolved}\n"
            "Please make sure the path is correct and the file exists."
        )

    if not resolved.is_file():
        raise FileNotFoundError(
            f"The path does not point to a regular file: {resolved}"
        )

    # ── Validate extension ────────────────────────────────────────────────────
    if resolved.suffix.lower() != ".pdf":
        raise ValueError(
            f"Expected a .pdf file, but received: '{resolved.suffix}' "
            f"(path: {resolved})"
        )

    # ── Load with PyPDFLoader ─────────────────────────────────────────────────
    try:
        loader = PyPDFLoader(str(resolved))
        documents: list[Document] = loader.load()
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load PDF '{resolved}': {exc}"
        ) from exc

    if not documents:
        raise RuntimeError(
            f"PyPDFLoader returned no documents for '{resolved}'. "
            "The file may be empty, image-only, or password-protected."
        )

    return documents
