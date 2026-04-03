"""Tests for BM25 sparse retrieval."""

from rag_engine.config import Settings
from rag_engine.models import Document, RetrievalMode
from rag_engine.sparse import SparseRetriever, _tokenize


class TestTokenizer:
    def test_basic(self) -> None:
        assert _tokenize("Hello World!") == ["hello", "world"]

    def test_empty(self) -> None:
        assert _tokenize("") == []

    def test_punctuation(self) -> None:
        assert _tokenize("it's a test, right?") == ["it", "s", "a", "test", "right"]


class TestSparseRetriever:
    def setup_method(self) -> None:
        self.retriever = SparseRetriever(Settings())
        self.retriever.add_documents([
            Document(content="Python is a programming language", source="doc1"),
            Document(content="JavaScript runs in the browser", source="doc2"),
            Document(content="Python and JavaScript are both popular", source="doc3"),
        ])

    def test_relevant_results(self) -> None:
        results = self.retriever.search("Python programming")
        assert len(results) > 0
        assert results[0].mode == RetrievalMode.SPARSE
        assert "Python" in results[0].content

    def test_ranking_order(self) -> None:
        results = self.retriever.search("Python")
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_empty_index(self) -> None:
        empty = SparseRetriever(Settings())
        assert empty.search("anything") == []

    def test_document_count(self) -> None:
        assert self.retriever.document_count == 3
