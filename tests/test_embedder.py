"""
test_embedder.py
----------------
Unit and integration tests for app.ingestion.embedder.

Tests are grouped into three areas:
    1. build_embeddings()       — embedding model factory
    2. build_vector_store()     — index construction + persistence
    3. load_vector_store()      — re-opening a persisted store
    4. similarity_search()      — retrieval correctness

All tests that touch the filesystem use pytest's tmp_path fixture so they
never pollute the real chroma_db directory.
"""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from app.core.config import settings
from app.ingestion.embedder import (
    build_embeddings,
    build_vector_store,
    load_vector_store,
    similarity_search,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def embeddings():
    """Return a shared embeddings instance (downloads model once per session)."""
    return build_embeddings(settings.DEFAULT_EMBEDDING_MODEL)


@pytest.fixture()
def sample_chunks() -> list[Document]:
    """A minimal set of Document chunks for testing."""
    return [
        Document(
            page_content="Fibromyalgia is a chronic pain disorder characterized by widespread musculoskeletal pain.",
            metadata={"source": "test.pdf", "page": 0, "chunk_index": 0, "chunk_total": 3},
        ),
        Document(
            page_content="Central sensitization plays a key role in the pathophysiology of fibromyalgia.",
            metadata={"source": "test.pdf", "page": 1, "chunk_index": 1, "chunk_total": 3},
        ),
        Document(
            page_content="Treatment options include pharmacological and non-pharmacological interventions.",
            metadata={"source": "test.pdf", "page": 2, "chunk_index": 2, "chunk_total": 3},
        ),
    ]


# ── 1. build_embeddings() ─────────────────────────────────────────────────────

class TestBuildEmbeddings:
    def test_returns_embedding_object(self, embeddings):
        assert embeddings is not None

    def test_can_embed_text(self, embeddings):
        vector = embeddings.embed_query("test query")
        assert isinstance(vector, list)
        assert len(vector) == 384   # all-MiniLM-L6-v2 output dim

    def test_normalized_embeddings(self, embeddings):
        """Vectors should be unit-norm (cosine similarity setup)."""
        import math
        vector = embeddings.embed_query("fibromyalgia")
        norm = math.sqrt(sum(v ** 2 for v in vector))
        assert abs(norm - 1.0) < 1e-4


# ── 2. build_vector_store() ───────────────────────────────────────────────────

class TestBuildVectorStore:
    def test_raises_on_empty_chunks(self, tmp_path):
        with pytest.raises(ValueError, match="empty"):
            build_vector_store([], persist_dir=str(tmp_path))

    def test_creates_persist_directory(self, tmp_path, sample_chunks):
        out_dir = tmp_path / "chroma_test"
        build_vector_store(sample_chunks, persist_dir=str(out_dir))
        assert out_dir.exists()

    def test_returns_chroma_store(self, tmp_path, sample_chunks):
        from langchain_chroma import Chroma
        store = build_vector_store(sample_chunks, persist_dir=str(tmp_path / "db"))
        assert isinstance(store, Chroma)

    def test_collection_contains_all_chunks(self, tmp_path, sample_chunks):
        store = build_vector_store(
            sample_chunks,
            persist_dir=str(tmp_path / "db"),
            collection_name="test_col",
        )
        # Chroma's _collection exposes the count
        assert store._collection.count() == len(sample_chunks)


# ── 3. load_vector_store() ────────────────────────────────────────────────────

class TestLoadVectorStore:
    def test_raises_if_dir_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="not found"):
            load_vector_store(persist_dir=str(tmp_path / "nonexistent"))

    def test_load_returns_same_count(self, tmp_path, sample_chunks):
        db_dir = str(tmp_path / "db")
        col = "reload_test"

        build_vector_store(sample_chunks, persist_dir=db_dir, collection_name=col)
        store = load_vector_store(persist_dir=db_dir, collection_name=col)

        assert store._collection.count() == len(sample_chunks)


# ── 4. similarity_search() ────────────────────────────────────────────────────

class TestSimilaritySearch:
    @pytest.fixture()
    def populated_store(self, tmp_path, sample_chunks):
        return build_vector_store(
            sample_chunks,
            persist_dir=str(tmp_path / "db"),
            collection_name="search_test",
        )

    def test_raises_on_bad_k(self, populated_store):
        with pytest.raises(ValueError, match="k must be"):
            similarity_search(populated_store, "pain", k=0)

    def test_returns_k_results(self, populated_store, sample_chunks):
        results = similarity_search(populated_store, "chronic pain fibromyalgia", k=2)
        assert len(results) == 2

    def test_results_are_documents(self, populated_store):
        results = similarity_search(populated_store, "treatment", k=1)
        assert isinstance(results[0], Document)

    def test_top_result_is_relevant(self, populated_store):
        """The top result for a pain query should be the pain-related chunk."""
        results = similarity_search(populated_store, "widespread musculoskeletal pain", k=1)
        assert "pain" in results[0].page_content.lower()

    def test_metadata_preserved(self, populated_store):
        results = similarity_search(populated_store, "fibromyalgia", k=1)
        meta = results[0].metadata
        assert "source" in meta
        assert "page" in meta
        assert "chunk_index" in meta
