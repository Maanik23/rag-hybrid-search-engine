"""Dense vector retrieval using PGVector."""

from __future__ import annotations

from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGVector

from rag_engine.config import Settings
from rag_engine.models import Document, RetrievalMode, SearchResult


class DenseRetriever:
    """PGVector-backed dense retrieval with configurable embeddings."""

    def __init__(self, settings: Settings, embeddings: Embeddings) -> None:
        self._settings = settings
        self._store = PGVector(
            embeddings=embeddings,
            collection_name=settings.collection_name,
            connection=settings.database_url,
            use_jsonb=True,
            async_mode=True,
        )

    async def add_documents(self, docs: list[Document]) -> None:
        """Index documents as dense vectors."""
        lc_docs = [
            LCDocument(
                page_content=d.content,
                metadata={**d.metadata, "source": d.source, "page": d.page},
            )
            for d in docs
        ]
        await self._store.aadd_documents(lc_docs)

    async def search(self, query: str, top_k: int | None = None) -> list[SearchResult]:
        """Retrieve the most semantically similar documents."""
        k = top_k or self._settings.dense_top_k
        results = await self._store.asimilarity_search_with_score(query, k=k)
        return [
            SearchResult(
                content=doc.page_content,
                score=score,
                source=doc.metadata.get("source", ""),
                page=doc.metadata.get("page"),
                mode=RetrievalMode.DENSE,
            )
            for doc, score in results
        ]
