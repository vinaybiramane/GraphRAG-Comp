from unittest.mock import MagicMock, patch

from graphrag_compare.core.ports.repositories import VectorRepository, VectorSearchResult


def test_vector_repository_port_exists():
    assert hasattr(VectorRepository, "upsert_chunks")
    assert hasattr(VectorRepository, "search")


def test_milvus_vector_repository_satisfies_port():
    with patch("graphrag_compare.adapters.persistence.milvus.vectors.connections"), \
         patch("graphrag_compare.adapters.persistence.milvus.vectors.Collection") as MockColl:
        mock_collection = MagicMock()
        MockColl.return_value = mock_collection

        from graphrag_compare.adapters.persistence.milvus.vectors import MilvusVectorRepository
        repo = MilvusVectorRepository(collection=mock_collection)
        assert isinstance(repo, VectorRepository)


def test_search_returns_list_of_chunk_ids():
    with patch("graphrag_compare.adapters.persistence.milvus.vectors.connections"), \
         patch("graphrag_compare.adapters.persistence.milvus.vectors.Collection") as MockColl:
        mock_collection = MagicMock()
        MockColl.return_value = mock_collection

        mock_hit = MagicMock()
        mock_hit.entity.get.return_value = "movie:1::0"
        mock_hit.distance = 0.95
        mock_collection.search.return_value = [[mock_hit, mock_hit]]

        from graphrag_compare.adapters.persistence.milvus.vectors import MilvusVectorRepository
        repo = MilvusVectorRepository(collection=mock_collection)
        results = repo.search(query_vector=[0.1] * 8, top_k=2)
        assert isinstance(results, list)
        assert len(results) == 2
        assert results[0].chunk_id == "movie:1::0"
