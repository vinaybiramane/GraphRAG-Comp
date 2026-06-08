from unittest.mock import MagicMock, patch

from graphrag_compare.core.models import Community, Entity, Relationship
from graphrag_compare.core.ports.repositories import GraphRepository


def test_graph_repository_port_exists():
    assert hasattr(GraphRepository, "upsert_entity")
    assert hasattr(GraphRepository, "upsert_relationship")
    assert hasattr(GraphRepository, "upsert_community")
    assert hasattr(GraphRepository, "get_neighbors")


def test_neo4j_graph_repository_satisfies_port():
    with patch("graphrag_compare.adapters.persistence.neo4j.graph.GraphDatabase"):
        from graphrag_compare.adapters.persistence.neo4j.graph import Neo4jGraphRepository
        mock_driver = MagicMock()
        repo = Neo4jGraphRepository(driver=mock_driver)
        assert isinstance(repo, GraphRepository)


def test_upsert_entity_runs_cypher():
    with patch("graphrag_compare.adapters.persistence.neo4j.graph.GraphDatabase"):
        from graphrag_compare.adapters.persistence.neo4j.graph import Neo4jGraphRepository
        mock_driver = MagicMock()
        mock_session = MagicMock()
        mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = MagicMock(return_value=False)

        repo = Neo4jGraphRepository(driver=mock_driver)
        entity = Entity(entity_id="person:nolan", name="Christopher Nolan", type="Person")
        repo.upsert_entity(entity)
        mock_session.run.assert_called_once()
