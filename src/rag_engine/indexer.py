"""Document indexer with page-level PDF support.

Splits documents into chunks and indexes them in both dense and sparse
retrievers so hybrid search works out of the box.
"""

from __future__ import annotations

from pathlib import Path

from rag_engine.models import Document


def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[str]:
    """Split text into overlapping chunks by character count."""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def load_pdf(path: str | Path) -> list[Document]:
    """Extract text from a PDF with page-level metadata."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    source = Path(path).name
    documents: list[Document] = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue

        for chunk in chunk_text(text):
            documents.append(
                Document(
                    content=chunk,
                    source=source,
                    page=page_num,
                    metadata={"page": page_num, "source": source},
                )
            )

    return documents


def load_text(content: str, source: str = "", chunk_size: int = 512) -> list[Document]:
    """Chunk raw text into Documents."""
    return [
        Document(content=chunk, source=source, metadata={"source": source})
        for chunk in chunk_text(content, chunk_size=chunk_size)
    ]
