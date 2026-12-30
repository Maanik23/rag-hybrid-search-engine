"""End-to-end test against a real PostgreSQL with PGVector."""

import os
from uuid import uuid4

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from rag_engine.config import Settings
from rag_engine.engine import SearchEngine
from rag_engine.models import Document, RetrievalMode

DATABASE_URL = os.getenv("RAG_TEST_DATABASE_URL", "")

DOCS = [
    Document(content="LangGraph builds stateful agents as a graph", source="agents", page=1),
    Document(content="BM25 ranks documents by term frequency", source="search", page=42),
    Document(content="PGVector stores embeddings inside PostgreSQL", source="database", page=7),
]


@pytest.mark.skipif(not DATABASE_URL, reason="set RAG_TEST_DATABASE_URL to run it")
@pytest.mark.parametrize("mode", list(RetrievalMode))
async def test_index_then_search(mode: RetrievalMode) -> None:
    settings = Settings(database_url=DATABASE_URL, collection_name=f"test_{uuid4().hex}")
    engine = SearchEngine(settings, DeterministicFakeEmbedding(size=64))
    assert await engine.index(DOCS) == 3

    results, used = await engine.search(DOCS[1].content, mode=mode)

    assert used == mode
    best = results[0]
    assert (best.content, best.source, best.page) == (DOCS[1].content, "search", 42)
