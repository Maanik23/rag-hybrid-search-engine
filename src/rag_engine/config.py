"""Engine configuration via environment variables."""

from __future__ import annotations

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = {"env_prefix": "RAG_", "env_file": ".env"}

    # Embeddings
    embedding_provider: str = "openai"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    api_key: str = ""

    # PostgreSQL + PGVector
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/rag_engine"
    collection_name: str = "documents"

    # Retrieval
    dense_top_k: int = 10
    sparse_top_k: int = 10
    final_top_k: int = 5
    rrf_k: int = 60  # Reciprocal Rank Fusion constant

    # Router
    dense_keywords: list[str] = ["meaning", "similar", "like", "about", "concept", "explain"]
    sparse_keywords: list[str] = ["exact", "keyword", "definition", "name", "code", "error"]

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
