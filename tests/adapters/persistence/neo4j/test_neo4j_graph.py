from unittest.mock import MagicMock, patch

from graphrag_compare.core.models import Community, Entity, Relationship
from graphrag_compare.core.ports.repositories import GraphRepository


def _make_neo4j_repo():
    """Return a Neo4jGraphRepository with a fully mocked driver."""
    from graphrag_compare.adapters.persistence.neo4j.graph import Neo4jGraphRepository
    mock_driver = MagicMock()
    mock_session = MagicMock()
    mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
    mock_driver.session.return_value.__exit__ = MagicMock(return_value=False)
    return Neo4jGraphRepository(driver=mock_driver), mock_session


def test_graph_repository_port_exists():
    assert hasattr(GraphRepository, "upsert_entity")
    assert hasattr(GraphRepository, "upsert_relationship")
    assert hasattr(GraphRepository, "upsert_community")
    assert hasattr(GraphRepository, "get_neighbors")
    # Plan 03 additions
    assert hasattr(GraphRepository, "get_all_entities")
    assert hasattr(GraphRepository, "get_all_relationships")
    assert hasattr(GraphRepository, "get_entity_by_id")
    assert hasattr(GraphRepository, "get_entity_count")
    assert hasattr(GraphRepository, "get_relationship_count")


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


# ── Bulk read method tests ─────────────────────────────────────────────────────

def test_get_all_entities_returns_entity_list():
    """get_all_entities should map Neo4j records to Entity objects."""
    with patch("graphrag_compare.adapters.persistence.neo4j.graph.GraphDatabase"):
        repo, mock_session = _make_neo4j_repo()

        # Simulate Neo4j returning two records
        mock_session.run.return_value = [
            {"entity_id": "person:nolan", "name": "Christopher Nolan", "type": "Person"},
            {"entity_id": "movie:inception", "name": "Inception", "type": "Movie"},
        ]

        entities = repo.get_all_entities()

        assert len(entities) == 2
        assert entities[0].entity_id == "person:nolan"
        assert entities[0].type == "Person"
        assert entities[1].entity_id == "movie:inception"
        mock_session.run.assert_called_once()


def test_get_all_entities_filters_none_entity_ids():
    """Records with null entity_id (e.g. Community nodes) must be skipped."""
    with patch("graphrag_compare.adapters.persistence.neo4j.graph.GraphDatabase"):
        repo, mock_session = _make_neo4j_repo()

        mock_session.run.return_value = [
            {"entity_id": None, "name": "Community0", "type": "Community"},
            {"entity_id": "person:nolan", "name": "Nolan", "type": "Person"},
        ]

        entities = repo.get_all_entities()

        assert len(entities) == 1
        assert entities[0].entity_id == "person:nolan"


def test_get_all_relationships_returns_relationship_list():
    """get_all_relationships should map Neo4j records to Relationship objects."""
    with patch("graphrag_compare.adapters.persistence.neo4j.graph.GraphDatabase"):
        repo, mock_session = _make_neo4j_repo()

        mock_session.run.return_value = [
            {
                "relationship_id": "rel:person:nolan:directed:movie:inception",
                "source_id": "person:nolan",
                "target_id": "movie:inception",
                "type": "DIRECTED",
                "evidence_chunk_ids": ["c0"],
            }
        ]

        rels = repo.get_all_relationships()

        assert len(rels) == 1
        assert rels[0].type == "DIRECTED"
        assert rels[0].source_id == "person:nolan"
        assert rels[0].evidence_chunk_ids == ["c0"]


def test_get_all_relationships_handles_null_evidence():
    """evidence_chunk_ids may be null in older Neo4j records — should default to []."""
    with patch("graphrag_compare.adapters.persistence.neo4j.graph.GraphDatabase"):
        repo, mock_session = _make_neo4j_repo()

        mock_session.run.return_value = [
            {
                "relationship_id": "rel:a:directed:b",
                "source_id": "person:a",
                "target_id": "movie:b",
                "type": "DIRECTED",
                "evidence_chunk_ids": None,
            }
        ]

        rels = repo.get_all_relationships()
        assert rels[0].evidence_chunk_ids == []


def test_get_entity_count_returns_integer():
    """get_entity_count should return the integer from the count query."""
    with patch("graphrag_compare.adapters.persistence.neo4j.graph.GraphDatabase"):
        repo, mock_session = _make_neo4j_repo()

        mock_record = MagicMock()
        mock_record.__getitem__ = MagicMock(return_value=42)
        mock_session.run.return_value.single.return_value = mock_record

        count = repo.get_entity_count()
        assert count == 42


def test_get_entity_by_id_found():
    """get_entity_by_id returns an Entity when found."""
    with patch("graphrag_compare.adapters.persistence.neo4j.graph.GraphDatabase"):
        repo, mock_session = _make_neo4j_repo()

        mock_session.run.return_value.single.return_value = {
            "entity_id": "person:nolan",
            "name": "Christopher Nolan",
            "type": "Person",
        }

        entity = repo.get_entity_by_id("person:nolan")

        assert entity is not None
        assert entity.entity_id == "person:nolan"
        assert entity.name == "Christopher Nolan"


def test_get_entity_by_id_not_found():
    """get_entity_by_id returns None when the entity doesn't exist."""
    with patch("graphrag_compare.adapters.persistence.neo4j.graph.GraphDatabase"):
        repo, mock_session = _make_neo4j_repo()
        mock_session.run.return_value.single.return_value = None

        entity = repo.get_entity_by_id("person:nobody")
        assert entity is None
