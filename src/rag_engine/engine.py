"""Core search engine — ties together routing, retrieval, and fusion."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from rag_engine.config import Settings
from rag_engine.dense import DenseRetriever
from rag_engine.hybrid import reciprocal_rank_fusion
from rag_engine.models import Document, RetrievalMode, SearchResult
from rag_engine.router import QueryRouter
from rag_engine.sparse import SparseRetriever


class SearchEngine:
    """Unified search interface with dynamic routing and RRF fusion."""

    def __init__(self, settings: Settings, embeddings: Embeddings) -> None:
        self._settings = settings
        self._router = QueryRouter(settings)
        self._dense = DenseRetriever(settings, embeddings)
        self._sparse = SparseRetriever(settings)

    async def index(self, docs: list[Document]) -> int:
        """Index documents in both dense and sparse stores."""
        await self._dense.add_documents(docs)
        self._sparse.add_documents(docs)
        return len(docs)

    async def search(
        self,
        query: str,
        mode: RetrievalMode | None = None,
        top_k: int | None = None,
    ) -> tuple[list[SearchResult], RetrievalMode]:
        """Search with automatic or explicit mode selection.

        Returns the results and the retrieval mode that was actually used.
        """
        resolved_mode = mode or self._router.route(query)
        k = top_k or self._settings.final_top_k

        match resolved_mode:
            case RetrievalMode.DENSE:
                results = await self._dense.search(query, top_k=k)
            case RetrievalMode.SPARSE:
                results = self._sparse.search(query, top_k=k)
            case RetrievalMode.HYBRID:
                dense_results = await self._dense.search(query)
                sparse_results = self._sparse.search(query)
                results = reciprocal_rank_fusion(
                    [dense_results, sparse_results],
                    k=self._settings.rrf_k,
                    top_k=k,
                )

        return results, resolved_mode
