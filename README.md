# RAG Hybrid Search Engine

[![CI](https://github.com/Maanik23/rag-hybrid-search-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Maanik23/rag-hybrid-search-engine/actions)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A hybrid retrieval engine that combines **dense vector search** (PGVector) with **sparse keyword search** (BM25) using **Reciprocal Rank Fusion**. Includes a dynamic query router that automatically picks the optimal retrieval strategy per query.

## Architecture

```mermaid
graph TD
    A[Query] --> B[Query Router]
    B -->|Semantic| C[Dense Retriever - PGVector]
    B -->|Keyword| D[Sparse Retriever - BM25]
    B -->|Ambiguous| E[Both]
    C --> F[Reciprocal Rank Fusion]
    D --> F
    E --> F
    F --> G[Top-K Results]

    style C fill:#4A90D9,color:#fff
    style D fill:#7B68EE,color:#fff
    style F fill:#E8575A,color:#fff
```

## How It Works

### Retrieval Modes

| Mode | Strategy | Best For |
|---|---|---|
| **Dense** | PGVector cosine similarity on embeddings | Semantic / conceptual queries |
| **Sparse** | BM25 term frequency ranking | Exact keywords, error codes, names |
| **Hybrid** | Both → fused via RRF | General queries |

### Dynamic Query Router

The router classifies queries automatically:

- **Quoted phrases** (`"connection refused"`) → Sparse (exact match intent)
- **Short keywords** (`FastAPI`) → Sparse
- **Semantic signals** (`explain how...`, `similar to...`) → Dense
- **Mixed / ambiguous** → Hybrid (both strategies contribute)

### Reciprocal Rank Fusion (RRF)

Instead of normalizing incompatible scores from different retrievers, RRF uses rank position:

```
RRF_score(d) = Σ 1/(k + rank_i(d))
```

This produces a single ranked list without normalizing the scores first.

## Quick Start

```bash
git clone https://github.com/Maanik23/rag-hybrid-search-engine.git
cd rag-hybrid-search-engine
pip install -e ".[dev]"

# Start PostgreSQL with PGVector
docker compose up postgres -d

cp .env.example .env
# Edit .env: add your OpenAI API key

uvicorn rag_engine.api:create_app --factory --reload
```

The BM25 index lives in memory, so index your documents again after a restart.

On Windows, start everything with `docker compose up` instead: the async PostgreSQL driver does not work with the default Windows event loop.

## API

```bash
# Index a document
curl -X POST http://localhost:8000/index \
  -H "Content-Type: application/json" \
  -d '{
    "content": "LangGraph is a framework for stateful multi-agent apps...",
    "source": "langgraph_docs",
    "page": 1
  }'

# Search (auto-routed)
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "how do agents share state?"}'

# Force a specific mode
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "BM25 algorithm", "mode": "sparse", "top_k": 3}'
```

## Programmatic Usage

```python
import asyncio
from langchain_openai import OpenAIEmbeddings
from rag_engine.config import Settings
from rag_engine.engine import SearchEngine
from rag_engine.models import Document

async def main():
    settings = Settings()
    engine = SearchEngine(settings, OpenAIEmbeddings(
        model=settings.embedding_model, api_key=settings.api_key
    ))

    await engine.index([
        Document(content="PGVector enables vector similarity search in PostgreSQL", source="docs"),
    ])

    results, mode = await engine.search("vector database")
    for r in results:
        print(f"[{mode.value}] {r.score:.4f}: {r.content[:80]}")

asyncio.run(main())
```

## Configuration

All settings via environment variables (prefix: `RAG_`):

| Variable | Default | Description |
|---|---|---|
| `RAG_EMBEDDING_PROVIDER` | `openai` | Embedding provider |
| `RAG_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `RAG_API_KEY` | *(required)* | API key for embeddings |
| `RAG_DATABASE_URL` | `postgresql+psycopg://...` | PostgreSQL + PGVector connection |
| `RAG_DENSE_TOP_K` | `10` | Dense retriever candidate count |
| `RAG_SPARSE_TOP_K` | `10` | Sparse retriever candidate count |
| `RAG_FINAL_TOP_K` | `5` | Final results after RRF fusion |
| `RAG_RRF_K` | `60` | RRF constant (higher = less top-rank bias) |

## Development

```bash
pip install -e ".[dev]"
pytest --cov=rag_engine
ruff check src/ tests/
```

The end-to-end test needs PostgreSQL with PGVector and is skipped without it. Set `RAG_TEST_DATABASE_URL` to run it. CI runs it on every push.

## Tech Stack

- **[PGVector](https://github.com/pgvector/pgvector)**: PostgreSQL vector similarity extension
- **[BM25 (rank-bm25)](https://github.com/dorianbrown/rank_bm25)**: Okapi BM25 sparse retrieval
- **[LangChain](https://github.com/langchain-ai/langchain)**: Embedding model abstraction
- **[FastAPI](https://fastapi.tiangolo.com/)**: Async REST API
- **[Pydantic v2](https://docs.pydantic.dev/)**: Typed models and configuration

## License

[MIT](LICENSE)
