from __future__ import annotations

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
