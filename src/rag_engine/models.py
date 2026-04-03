"""Domain models for documents, queries, and search results."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class RetrievalMode(StrEnum):
    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"


class Document(BaseModel):
    """A chunked document with optional page-level metadata."""

    content: str
    metadata: dict = Field(default_factory=dict)
    source: str = ""
    page: int | None = None

    @property
    def doc_id(self) -> str:
        return f"{self.source}:p{self.page}" if self.page else self.source


class SearchResult(BaseModel):
    """A single retrieval result with its score and provenance."""

    content: str
    score: float
    source: str = ""
    page: int | None = None
    mode: RetrievalMode = RetrievalMode.HYBRID


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    mode: RetrievalMode = RetrievalMode.HYBRID
    top_k: int = Field(default=5, ge=1, le=50)


class QueryResponse(BaseModel):
    results: list[SearchResult]
    mode_used: RetrievalMode
    query: str


class IndexRequest(BaseModel):
    content: str = Field(..., min_length=1)
    source: str = ""
    page: int | None = None
    metadata: dict = Field(default_factory=dict)


class IndexResponse(BaseModel):
    indexed: int
    source: str
