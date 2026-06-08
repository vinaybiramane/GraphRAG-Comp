from graphrag_compare.core.ports.repositories import (
    ChunkRepository,
    DocumentRepository,
    IngestionStateRepository,
)


def test_ports_are_protocols_with_expected_methods():
    assert hasattr(DocumentRepository, "upsert")
    assert hasattr(DocumentRepository, "get")
    assert hasattr(DocumentRepository, "list_ids")
    assert hasattr(ChunkRepository, "add_many")
    assert hasattr(ChunkRepository, "get_by_doc")
    assert hasattr(IngestionStateRepository, "set_state")
    assert hasattr(IngestionStateRepository, "get_state")
    assert hasattr(IngestionStateRepository, "is_done")
