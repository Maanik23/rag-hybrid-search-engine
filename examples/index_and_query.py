"""Example: index documents and run hybrid search queries."""

import asyncio

from langchain_openai import OpenAIEmbeddings

from rag_engine.config import Settings
from rag_engine.engine import SearchEngine
from rag_engine.models import Document, RetrievalMode


async def main() -> None:
    settings = Settings()
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model, api_key=settings.api_key
    )
    engine = SearchEngine(settings, embeddings)

    # Index sample documents
    docs = [
        Document(
            content="LangGraph is a framework for building stateful multi-agent "
            "applications with LLMs. It extends LangChain with graph-based "
            "orchestration and built-in persistence.",
            source="langgraph_docs",
            page=1,
        ),
        Document(
            content="BM25 is a ranking function used in information retrieval. "
            "It ranks documents based on query term frequency, inverse document "
            "frequency, and document length normalization.",
            source="ir_textbook",
            page=42,
        ),
        Document(
            content="Reciprocal Rank Fusion (RRF) combines results from multiple "
            "retrieval systems by summing 1/(k+rank) for each result across "
            "all systems, producing a unified ranking.",
            source="ir_textbook",
            page=87,
        ),
        Document(
            content="PGVector is a PostgreSQL extension for vector similarity "
            "search. It supports ivfflat and HNSW indexes for approximate "
            "nearest neighbor queries.",
            source="pgvector_docs",
            page=1,
        ),
    ]

    count = await engine.index(docs)
    print(f"Indexed {count} documents\n")

    # Query examples
    queries = [
        ("What is LangGraph used for?", None),  # auto-routed
        ("BM25", None),  # short → sparse
        ("explain how hybrid search works", None),  # semantic → dense
        ("vector similarity search", RetrievalMode.HYBRID),  # forced hybrid
    ]

    for query, mode in queries:
        results, mode_used = await engine.search(query, mode=mode, top_k=2)
        print(f"Query: {query!r}")
        print(f"  Mode: {mode_used.value}")
        for r in results:
            print(f"  [{r.score:.4f}] {r.content[:80]}...")
        print()


if __name__ == "__main__":
    asyncio.run(main())
