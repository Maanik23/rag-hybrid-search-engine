# Contributing

Contributions are welcome! Here's how to get started.

## Development Setup

```bash
git clone https://github.com/Maanik23/rag-hybrid-search-engine.git
cd rag-hybrid-search-engine
pip install -e ".[dev]"

# Start PostgreSQL with PGVector
docker compose up postgres -d
```

## Workflow

1. Fork the repo and create a feature branch from `main`
2. Make your changes with tests
3. Run the checks:
   ```bash
   ruff check src/ tests/
   pytest --cov=rag_engine
   ```
4. Open a PR with a clear description

## Code Style

- Python 3.11+ with type hints
- Formatted with [Ruff](https://docs.astral.sh/ruff/)
- Pydantic v2 for all data models

## Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/).
