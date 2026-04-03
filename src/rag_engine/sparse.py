"""BM25 sparse retrieval — keyword-based ranking without embeddings."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from rag_engine.config import Settings
from rag_engine.models import Document, RetrievalMode, SearchResult


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer."""
    return re.findall(r"\w+", text.lower())


class SparseRetriever:
    """In-memory BM25 index for fast keyword-based retrieval."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._documents: list[Document] = []
        self._index: BM25Okapi | None = None

    def add_documents(self, docs: list[Document]) -> None:
        """Add documents and rebuild the BM25 index."""
        self._documents.extend(docs)
        corpus = [_tokenize(d.content) for d in self._documents]
        self._index = BM25Okapi(corpus)

    def search(self, query: str, top_k: int | None = None) -> list[SearchResult]:
        """Retrieve documents ranked by BM25 relevance."""
        if not self._index or not self._documents:
            return []

        k = top_k or self._settings.sparse_top_k
        tokens = _tokenize(query)
        scores = self._index.get_scores(tokens)

        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]

        return [
            SearchResult(
                content=self._documents[idx].content,
                score=float(score),
                source=self._documents[idx].source,
                page=self._documents[idx].page,
                mode=RetrievalMode.SPARSE,
            )
            for idx, score in ranked
            if score > 0
        ]

    @property
    def document_count(self) -> int:
        return len(self._documents)
