"""
embedder.py
-----------
Embedding and vector-store module for the RAG pipeline (Stage 4).

Takes chunked LangChain Document objects, embeds them with a free local
HuggingFace sentence-transformers model, and persists them in a Chroma
vector database for similarity search.

Model choice: 'BAAI/bge-base-en-v1.5'  (upgraded from all-MiniLM-L6-v2)
    - 768-dimensional dense vectors  (2x richer than MiniLM's 384-dim)
    - Ranked #1 on MTEB retrieval benchmarks for its size class
    - Asymmetric retrieval: separate query_instruction for queries vs docs
    - ~110 M parameters — still runs comfortably on CPU
    - Fully local; no API key required

Why BGE over MiniLM?
    MiniLM is optimised for symmetric similarity (sentence pairs).
    BGE-base is optimised for *asymmetric* retrieval (short query → long doc),
    which is exactly the RAG use-case.  Real-world retrieval quality is
    measurably better, especially for longer biomedical passages.

Pipeline position:
    chunk_documents() -> [chunk Documents]
                      -> build_vector_store()
                      -> [Chroma collection on disk]
                      -> load_vector_store()  (at query time)
                      -> Retriever  (next stage)

Public API:
    build_vector_store(chunks, persist_dir, collection_name, model_name)
        Embeds chunks and persists the Chroma collection to disk.

    load_vector_store(persist_dir, collection_name, model_name)
        Re-opens a previously persisted Chroma collection (read-only).

    similarity_search(store, query, k)
        Helper: returns the top-k most relevant Document chunks for a query.
"""

from __future__ import annotations

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import settings

# ── Defaults ──────────────────────────────────────────────────────────────────
# BGE models use *asymmetric* retrieval: queries get a special instruction
# prefix so the model knows to match them against full document passages.
# This is applied automatically via the BGEEmbeddings subclass below.
BGE_QUERY_INSTRUCTION   = "Represent this sentence for searching relevant passages: "


# ── BGE-aware embedding class ─────────────────────────────────────────────────

class BGEEmbeddings(HuggingFaceEmbeddings):
    """HuggingFaceEmbeddings subclass that applies the BGE query instruction.

    BGE uses *asymmetric* retrieval: documents are embedded as-is, but queries
    must be prefixed with a special instruction so the model produces a
    representation optimised for *searching* rather than *being searched*.

    Overriding embed_query() is the cleanest way to inject this prefix without
    touching the rest of the LangChain embedding interface.
    """

    def embed_query(self, text: str) -> list[float]:
        """Prepend BGE query instruction then embed."""
        return super().embed_query(BGE_QUERY_INSTRUCTION + text)


# ── Embedding factory ──────────────────────────────────────────────────────────

def build_embeddings(model_name: str | None = None) -> BGEEmbeddings:
    """Create a BGE-aware HuggingFace embedding function.

    Downloads the model on first use and caches it locally in
    ~/.cache/huggingface/hub/.  Subsequent calls reuse the cache instantly.

    Returns a :class:`BGEEmbeddings` instance whose embed_query() automatically
    prepends the BGE query instruction for asymmetric retrieval.

    Args:
        model_name: HuggingFace model identifier.
                    Default: 'BAAI/bge-base-en-v1.5' (768-dim, MTEB #1 retrieval).

    Returns:
        A :class:`BGEEmbeddings` instance ready for use with Chroma.
    """
    model_name = model_name or settings.DEFAULT_EMBEDDING_MODEL
    return BGEEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},   # cosine similarity
    )


# ── Vector store builder ──────────────────────────────────────────────────────

def build_vector_store(
    chunks: list[Document],
    persist_dir: str | None = None,
    collection_name: str | None = None,
    model_name: str | None = None,
) -> Chroma:
    """Embed chunks and persist them in a local Chroma vector store.

    If a collection already exists at ``persist_dir``, this will **add** the
    new chunks to it rather than overwriting it.  Delete the directory first
    if you want a clean rebuild.

    Args:
        chunks:          Non-empty list of :class:`Document` chunks, typically
                         the output of ``chunk_documents()``.
        persist_dir:     Directory path where Chroma will write its SQLite DB
                         and binary index files.  Created automatically if it
                         does not exist.
        collection_name: Name of the Chroma collection.  Use different names
                         to keep multiple document sets in the same directory.
        model_name:      HuggingFace sentence-transformers model to use for
                         embedding.

    Returns:
        The populated :class:`Chroma` vector store instance.

    Raises:
        ValueError: If ``chunks`` is empty.
    """
    if not chunks:
        raise ValueError(
            "chunks list is empty. "
            "Pass the output of chunk_documents() directly."
        )

    persist_dir = persist_dir or settings.CHROMA_DIR
    collection_name = collection_name or settings.DEFAULT_COLLECTION_NAME
    model_name = model_name or settings.DEFAULT_EMBEDDING_MODEL

    Path(persist_dir).mkdir(parents=True, exist_ok=True)

    embeddings = build_embeddings(model_name)

    print(
        f"[embedder] Embedding {len(chunks)} chunks with '{model_name}'…"
        f"\n[embedder] Persisting to '{persist_dir}' "
        f"(collection: '{collection_name}')…"
    )

    store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=persist_dir,
    )

    print(f"[embedder] Done. {len(chunks)} chunks stored successfully.")
    return store


# ── Vector store loader ───────────────────────────────────────────────────────

def load_vector_store(
    persist_dir: str | None = None,
    collection_name: str | None = None,
    model_name: str | None = None,
) -> Chroma:
    """Re-open a previously persisted Chroma vector store (read-only).

    Call this at query time instead of ``build_vector_store()`` to avoid
    re-embedding the entire corpus on every run.

    Args:
        persist_dir:     Directory where the Chroma DB was persisted.
        collection_name: Name of the Chroma collection to open.
        model_name:      Must match the model used during ``build_vector_store()``.

    Returns:
        A :class:`Chroma` instance connected to the persisted collection.

    Raises:
        FileNotFoundError: If ``persist_dir`` does not exist.
    """
    persist_dir = persist_dir or settings.CHROMA_DIR
    collection_name = collection_name or settings.DEFAULT_COLLECTION_NAME
    model_name = model_name or settings.DEFAULT_EMBEDDING_MODEL

    resolved = Path(persist_dir).resolve()
    if not resolved.exists():
        raise FileNotFoundError(
            f"Chroma persist directory not found: {resolved}\n"
            "Run build_vector_store() first to create the index."
        )

    embeddings = build_embeddings(model_name)

    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(resolved),
    )


# ── Similarity search helper ──────────────────────────────────────────────────

def similarity_search(
    store: Chroma,
    query: str,
    k: int = 5,
) -> list[Document]:
    """Return the top-k most semantically similar chunks for a query.

    Args:
        store: A Chroma vector store instance (from build or load).
        query: Natural-language question or keyword phrase.
        k:     Number of chunks to return. Default: 5.

    Returns:
        List of up to ``k`` :class:`Document` objects, ordered by relevance
        (most similar first).

    Raises:
        ValueError: If ``k`` < 1.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")

    return store.similarity_search(query, k=k)
