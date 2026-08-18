"""
test_chain.py
-------------
Unit tests for app.rag.chain and app.rag.retriever.

Uses pytest monkeypatch and unittest.mock to avoid:
    - Requiring a real GROQ_API_KEY during CI
    - Requiring a pre-built Chroma index
    - Making real LLM API calls

Tests cover:
    1. build_retriever()   — error on missing index dir
    2. build_rag_chain()   — error on missing API key
    3. ask()               — correct output structure (mocked LLM)
    4. FastAPI /ask route  — end-to-end HTTP test with mocked chain
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document


# ── 1. retriever.py ───────────────────────────────────────────────────────────

class TestBuildRetriever:
    def test_raises_if_index_missing(self, tmp_path):
        from app.rag.retriever import build_retriever
        with pytest.raises(FileNotFoundError):
            build_retriever(persist_dir=str(tmp_path / "nonexistent"))

    def test_raises_on_bad_k(self, tmp_path):
        from app.rag.retriever import build_retriever
        # create dummy dir so FileNotFoundError doesn't fire first
        (tmp_path / "db").mkdir()
        with patch("app.rag.retriever.load_vector_store") as mock_load:
            mock_store = MagicMock()
            mock_load.return_value = mock_store
            from app.rag.retriever import build_retriever
            with pytest.raises(ValueError, match="k must be"):
                build_retriever(persist_dir=str(tmp_path / "db"), k=0)

    def test_retrieve_raises_on_empty_query(self):
        from app.rag.retriever import retrieve
        mock_retriever = MagicMock()
        with pytest.raises(ValueError, match="non-empty"):
            retrieve(mock_retriever, "   ")


# ── 2. chain.py ───────────────────────────────────────────────────────────────

class TestBuildRagChain:
    def test_raises_without_api_key(self, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        from app.rag import chain as chain_mod
        mock_retriever = MagicMock()
        with pytest.raises(EnvironmentError, match="GROQ_API_KEY"):
            chain_mod.build_rag_chain(mock_retriever)

    def test_builds_chain_with_api_key(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "test-key-123")
        with patch("app.rag.chain.ChatGroq") as mock_groq:
            mock_groq.return_value = MagicMock()
            from app.rag import chain as chain_mod
            mock_retriever = MagicMock()
            # Should not raise
            result = chain_mod.build_rag_chain(mock_retriever)
            assert result is not None


class TestAsk:
    def _make_mock_docs(self) -> list[Document]:
        return [
            Document(
                page_content="Fibromyalgia is characterized by widespread pain.",
                metadata={"source": "test.pdf", "page": 0, "chunk_index": 0},
            )
        ]

    def test_raises_on_empty_question(self):
        from app.rag.chain import ask
        mock_chain = MagicMock()
        mock_retriever = MagicMock()
        with pytest.raises(ValueError, match="non-empty"):
            ask(mock_chain, mock_retriever, "  ")

    def test_returns_answer_and_sources(self):
        from app.rag.chain import ask
        mock_docs = self._make_mock_docs()

        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = mock_docs

        mock_chain = MagicMock()
        mock_chain.invoke.return_value = {
            "answer": "Fibromyalgia is a chronic pain disorder.",
            "context": mock_docs
        }

        result = ask(mock_chain, mock_retriever, "What is fibromyalgia?")

        assert isinstance(result, dict)
        assert "answer" in result
        assert "sources" in result
        assert result["answer"] == "Fibromyalgia is a chronic pain disorder."
        assert result["sources"] == mock_docs

    def test_retriever_called_with_question(self):
        from app.rag.chain import ask
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = {"answer": "answer", "context": []}

        ask(mock_chain, mock_retriever, "test question")
        mock_retriever.invoke.assert_called_once_with("test question")


# ── 3. FastAPI /ask endpoint ──────────────────────────────────────────────────

class TestAskEndpoint:
    @pytest.fixture()
    def client_with_mock_chain(self):
        """Return a TestClient with the chain state pre-loaded (mocked)."""
        from fastapi.testclient import TestClient
        from app.api.main import app
        from app.api.dependencies import _state

        mock_docs = [
            Document(
                page_content="Central sensitization is a key mechanism.",
                metadata={"page": 3, "chunk_index": 12, "source": "test.pdf"},
            )
        ]
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = mock_docs

        mock_chain = MagicMock()
        mock_chain.invoke.return_value = {
            "answer": "Central sensitization plays a key role.",
            "context": mock_docs
        }

        _state["retriever"] = mock_retriever
        _state["chain"]     = mock_chain

        with TestClient(app) as client:
            yield client

        _state.clear()

    def test_ask_returns_200(self, client_with_mock_chain):
        resp = client_with_mock_chain.post(
            "/ask", json={"question": "What is central sensitization?"}
        )
        assert resp.status_code == 200

    def test_ask_response_schema(self, client_with_mock_chain):
        resp = client_with_mock_chain.post(
            "/ask", json={"question": "What treatments exist?"}
        )
        data = resp.json()
        assert "answer" in data
        assert "sources" in data
        assert "model" in data
        assert isinstance(data["sources"], list)

    def test_ask_source_has_page_and_preview(self, client_with_mock_chain):
        resp = client_with_mock_chain.post(
            "/ask", json={"question": "Explain fibromyalgia symptoms."}
        )
        source = resp.json()["sources"][0]
        assert "page" in source
        assert "chunk_index" in source
        assert "text_preview" in source

    def test_ask_empty_question_rejected(self, client_with_mock_chain):
        resp = client_with_mock_chain.post("/ask", json={"question": ""})
        assert resp.status_code == 422   # Pydantic validation error

    def test_health_endpoint(self, client_with_mock_chain):
        resp = client_with_mock_chain.get("/health")
        assert resp.status_code == 200
        assert resp.json()["index_loaded"] is True

    def test_503_when_index_not_loaded(self):
        from fastapi.testclient import TestClient
        from app.api.main import app
        from app.api.dependencies import _state
        _state.clear()
        with TestClient(app) as client:
            resp = client.post("/ask", json={"question": "test"})
        assert resp.status_code == 503
