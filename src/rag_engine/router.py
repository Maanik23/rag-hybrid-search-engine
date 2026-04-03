"""Dynamic query router — picks the optimal retrieval strategy per query.

Routes queries to dense, sparse, or hybrid retrieval based on query
characteristics. Factual / keyword-heavy queries favour BM25; conceptual
/ semantic queries favour vector search; ambiguous queries use both.
"""

from __future__ import annotations

import re

from rag_engine.config import Settings
from rag_engine.models import RetrievalMode


class QueryRouter:
    """Rule-based router that classifies queries into retrieval modes."""

    def __init__(self, settings: Settings) -> None:
        self._dense_signals = set(settings.dense_keywords)
        self._sparse_signals = set(settings.sparse_keywords)

    def route(self, query: str) -> RetrievalMode:
        """Classify a query into the best retrieval mode."""
        tokens = set(re.findall(r"\w+", query.lower()))

        dense_hits = len(tokens & self._dense_signals)
        sparse_hits = len(tokens & self._sparse_signals)

        # Quoted phrases → user wants exact match → sparse
        if '"' in query or "'" in query:
            return RetrievalMode.SPARSE

        # Short, keyword-like queries → sparse
        if len(tokens) <= 2 and sparse_hits == 0 and dense_hits == 0:
            return RetrievalMode.SPARSE

        if sparse_hits > dense_hits:
            return RetrievalMode.SPARSE
        if dense_hits > sparse_hits:
            return RetrievalMode.DENSE

        # Default: let both strategies contribute
        return RetrievalMode.HYBRID
