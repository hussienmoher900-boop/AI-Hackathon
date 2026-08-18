"""
retriever.py
------------
Retriever layer for the RAG pipeline (Stage 5a).

Wraps the persisted Chroma vector store and applies a Cross-Encoder Reranking
step before returning the documents to the LLM.

Search strategy: MMR (Maximal Marginal Relevance) + Cross-Encoder
    Instead of returning the k most similar chunks directly, we fetch a much larger 
    candidate pool (fetch_k=20), then pass these 20 chunks through a highly accurate
    neural model (CrossEncoder) which scores each chunk against the query. 
    Only the top k (5) highest-scoring chunks are finally returned.

Pipeline position:
    Chroma (on disk)
        -> load_vector_store()
        -> build_retriever()          <- this module
        -> [RerankingRetriever]
        -> RAG chain (chain.py)
"""

from __future__ import annotations
from typing import List, Any

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from sentence_transformers import CrossEncoder

from app.ingestion.embedder import load_vector_store

from app.core.config import settings

# MMR candidate pool: retrieve this many from Chroma before re-ranking.
# We pull 20 chunks using MMR, then the Cross-Encoder selects the top 5.
DEFAULT_FETCH_K = 20

# MMR lambda: 0.0 = max diversity, 1.0 = max relevance.
DEFAULT_LAMBDA_MULT = 0.7


class RerankingRetriever(BaseRetriever):
    """Retriever that wraps a base retriever and applies Cross-Encoder reranking."""
    
    base_retriever: BaseRetriever
    cross_encoder: Any
    k: int = 5
    
    class Config:
        arbitrary_types_allowed = True
        
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        # 1. Fetch larger candidate pool from the base Chroma retriever
        docs = self.base_retriever.invoke(query, config={"callbacks": run_manager.get_child()})
        if not docs:
            return []
            
        # 2. Score each document against the query using the Cross-Encoder
        pairs = [[query, doc.page_content] for doc in docs]
        scores = self.cross_encoder.predict(pairs)
        
        # 3. Sort documents by their new scores in descending order
        scored_docs = list(zip(docs, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # 4. Return only the top k highly relevant documents
        top_docs = [doc for doc, score in scored_docs[:self.k]]
        return top_docs


def build_retriever(
    persist_dir: str | None = None,
    collection_name: str | None = None,
    model_name: str | None = None,
    k: int | None = None,
    fetch_k: int = DEFAULT_FETCH_K,
    lambda_mult: float = DEFAULT_LAMBDA_MULT,
) -> BaseRetriever:
    """Load the Chroma vector store and return a Reranking Retriever.

    Args:
        persist_dir:     Path to the Chroma persist directory.
        collection_name: Name of the Chroma collection to open.
        model_name:      HuggingFace model used during indexing -- must match.
        k:               Number of final chunks to return (default: 5).
        fetch_k:         Candidate pool size for MMR (default: 20).
        lambda_mult:     MMR balance (default: 0.7).

    Returns:
        A :class:`RerankingRetriever` wrapping the vector store.
    """
    persist_dir = persist_dir or settings.CHROMA_DIR
    collection_name = collection_name or settings.DEFAULT_COLLECTION_NAME
    model_name = model_name or settings.DEFAULT_EMBEDDING_MODEL
    k = k if k is not None else settings.DEFAULT_K

    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    if fetch_k < k:
        raise ValueError(f"fetch_k ({fetch_k}) must be >= k ({k}).")

    store = load_vector_store(
        persist_dir=persist_dir,
        collection_name=collection_name,
        model_name=model_name,
    )

    # Note: we tell the base retriever to return `fetch_k` docs!
    base_retriever = store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": fetch_k, 
            "fetch_k": fetch_k * 2, # fetch 40 internally for MMR to pick 20
            "lambda_mult": lambda_mult,
        },
    )

    print("[retriever] Loading Cross-Encoder model (ms-marco-MiniLM-L-6-v2)...")
    cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

    return RerankingRetriever(
        base_retriever=base_retriever,
        cross_encoder=cross_encoder,
        k=k
    )


def retrieve(retriever: BaseRetriever, query: str) -> list[Document]:
    """Return relevant Document chunks for a query."""
    if not query or not query.strip():
        raise ValueError("query must be a non-empty string.")

    return retriever.invoke(query)
