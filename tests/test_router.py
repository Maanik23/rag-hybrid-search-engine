"""Tests for the dynamic query router."""

from rag_engine.config import Settings
from rag_engine.models import RetrievalMode
from rag_engine.router import QueryRouter


class TestQueryRouter:
    def setup_method(self) -> None:
        self.router = QueryRouter(Settings())

    def test_semantic_query_routes_dense(self) -> None:
        assert self.router.route("explain how embeddings work") == RetrievalMode.DENSE

    def test_keyword_query_routes_sparse(self) -> None:
        assert self.router.route("exact error code 404") == RetrievalMode.SPARSE

    def test_quoted_phrase_routes_sparse(self) -> None:
        assert self.router.route('"connection refused"') == RetrievalMode.SPARSE

    def test_apostrophe_is_not_a_quote(self) -> None:
        assert self.router.route("What's the meaning of this concept") == RetrievalMode.DENSE

    def test_short_keyword_routes_sparse(self) -> None:
        assert self.router.route("FastAPI") == RetrievalMode.SPARSE

    def test_ambiguous_routes_hybrid(self) -> None:
        assert self.router.route("how to set up a database connection") == RetrievalMode.HYBRID

    def test_mixed_signals_resolve_correctly(self) -> None:
        # "explain" (dense) + "exact" (sparse) → tied → hybrid
        result = self.router.route("explain the exact algorithm")
        assert result == RetrievalMode.HYBRID
