from __future__ import annotations

from graphrag_compare.config import Settings
from graphrag_compare.adapters.embeddings.fake import FakeEmbedder
from graphrag_compare.adapters.llm.fake import FakeLLM
from graphrag_compare.adapters.persistence.sqlite.chunks import SQLiteChunkRepository
from graphrag_compare.adapters.persistence.sqlite.connection import connect
from graphrag_compare.adapters.persistence.sqlite.documents import (
    SQLiteDocumentRepository,
)
from graphrag_compare.adapters.persistence.sqlite.ingestion_state import (
    SQLiteIngestionStateRepository,
)
from graphrag_compare.core.ports.embeddings import EmbeddingProvider
from graphrag_compare.core.ports.llm import LLMProvider


class Container:
    """Composition root. Builds concrete adapters from Settings.

    This is the ONLY place that knows which concrete implementation backs each
    port. Swapping providers/stores happens here, driven by config.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.llm: LLMProvider = self._build_llm(settings)
        self.embedder: EmbeddingProvider = self._build_embedder(settings)

        conn = connect(settings.sqlite_path)
        self._conn = conn
        self.documents = SQLiteDocumentRepository(conn)
        self.chunks = SQLiteChunkRepository(conn)
        self.ingestion_state = SQLiteIngestionStateRepository(conn)

    @staticmethod
    def _build_llm(settings: Settings) -> LLMProvider:
        if settings.llm_provider == "fake":
            return FakeLLM()
        if settings.llm_provider == "anthropic":
            from graphrag_compare.adapters.llm.anthropic import AnthropicLLM
            return AnthropicLLM(
                api_key=settings.anthropic_api_key,
                model=settings.anthropic_model,
            )
        raise ValueError(f"Unknown llm_provider: {settings.llm_provider}")

    @staticmethod
    def _build_embedder(settings: Settings) -> EmbeddingProvider:
        if settings.embedding_provider == "fake":
            return FakeEmbedder(dimension=settings.embedding_dim)
        if settings.embedding_provider == "sentence-transformers":
            from graphrag_compare.adapters.embeddings.sentence_transformers import (
                SentenceTransformerEmbedder,
            )
            return SentenceTransformerEmbedder(model_name=settings.embedding_model)
        raise ValueError(
            f"Unknown embedding_provider: {settings.embedding_provider}"
        )

    def close(self) -> None:
        self._conn.close()
