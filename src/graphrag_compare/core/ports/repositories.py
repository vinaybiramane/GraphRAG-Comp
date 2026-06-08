from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from graphrag_compare.core.models import Chunk, Document


@runtime_checkable
class DocumentRepository(Protocol):
    def upsert(self, document: Document) -> None:
        """Insert or replace a document by doc_id (idempotent)."""
        ...

    def get(self, doc_id: str) -> Document | None: ...

    def list_ids(self) -> list[str]: ...


@runtime_checkable
class ChunkRepository(Protocol):
    def add_many(self, chunks: list[Chunk]) -> None:
        """Insert chunks; replacing any existing chunk with the same chunk_id."""
        ...

    def get_by_doc(self, doc_id: str) -> list[Chunk]: ...

    def get(self, chunk_id: str) -> Chunk | None: ...


@runtime_checkable
class IngestionStateRepository(Protocol):
    """Tracks per-document, per-stage progress so ingestion is resumable."""

    def set_state(self, doc_id: str, stage: str, status: str) -> None: ...

    def get_state(self, doc_id: str, stage: str) -> str | None: ...

    def is_done(self, doc_id: str, stage: str) -> bool: ...


@dataclass
class VectorSearchResult:
    chunk_id: str
    score: float


@runtime_checkable
class VectorRepository(Protocol):
    """Port for the vector store (Milvus in production, fake for tests)."""

    def upsert_chunks(self, chunk_ids: list[str], vectors: list[list[float]], doc_ids: list[str] | None = None) -> None:
        """Store embeddings keyed by chunk_id."""
        ...

    def search(self, query_vector: list[float], top_k: int = 10) -> list[VectorSearchResult]:
        """Return top_k most similar chunk_ids with scores."""
        ...
