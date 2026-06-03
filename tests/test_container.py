from graphrag_compare.config import Settings
from graphrag_compare.container import Container
from graphrag_compare.core.ports.embeddings import EmbeddingProvider
from graphrag_compare.core.ports.llm import LLMProvider
from graphrag_compare.core.ports.repositories import (
    ChunkRepository,
    DocumentRepository,
    IngestionStateRepository,
)


def test_container_wires_fakes_by_default(tmp_path):
    settings = Settings(
        _env_file=None,
        sqlite_path=str(tmp_path / "t.db"),
        embedding_dim=8,
    )
    c = Container(settings)
    assert isinstance(c.llm, LLMProvider)
    assert isinstance(c.embedder, EmbeddingProvider)
    assert c.embedder.dimension == 8
    assert isinstance(c.documents, DocumentRepository)
    assert isinstance(c.chunks, ChunkRepository)
    assert isinstance(c.ingestion_state, IngestionStateRepository)


def test_container_unknown_provider_raises(tmp_path):
    settings = Settings(
        _env_file=None,
        sqlite_path=str(tmp_path / "t.db"),
        llm_provider="does-not-exist",
    )
    try:
        Container(settings)
        assert False, "expected ValueError"
    except ValueError as e:
        assert "does-not-exist" in str(e)
