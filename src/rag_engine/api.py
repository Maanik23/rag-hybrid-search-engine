"""FastAPI application for the hybrid search engine."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from rag_engine import __version__
from rag_engine.config import Settings
from rag_engine.engine import SearchEngine
from rag_engine.indexer import load_text
from rag_engine.models import (
    IndexRequest,
    IndexResponse,
    QueryRequest,
    QueryResponse,
    SearchResult,
)


def _get_embeddings(settings: Settings):
    """Instantiate the configured embedding model."""
    match settings.embedding_provider:
        case "openai":
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings(
                model=settings.embedding_model, api_key=settings.api_key
            )
        case provider:
            raise ValueError(f"Unsupported embedding provider: {provider}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    embeddings = _get_embeddings(settings)
    app.state.engine = SearchEngine(settings, embeddings)
    app.state.settings = settings
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG Hybrid Search Engine",
        description="Dense + Sparse retrieval with dynamic query routing and RRF fusion",
        version=__version__,
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health():
        return {"status": "ok", "version": __version__}

    @app.post("/index", response_model=IndexResponse)
    async def index_document(req: IndexRequest):
        engine: SearchEngine = app.state.engine
        docs = load_text(req.content, source=req.source)
        for d in docs:
            d.page = req.page
            d.metadata.update(req.metadata)
        count = await engine.index(docs)
        return IndexResponse(indexed=count, source=req.source)

    @app.post("/search", response_model=QueryResponse)
    async def search(req: QueryRequest):
        engine: SearchEngine = app.state.engine
        results, mode_used = await engine.search(
            query=req.query, mode=req.mode, top_k=req.top_k
        )
        return QueryResponse(results=results, mode_used=mode_used, query=req.query)

    return app
