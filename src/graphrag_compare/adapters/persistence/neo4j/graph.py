from __future__ import annotations

from neo4j import Driver, GraphDatabase

from graphrag_compare.core.models import Community, Entity, Relationship


class Neo4jGraphRepository:
    """Stores and queries the knowledge graph via Neo4j Cypher.

    Key Cypher patterns:
    - MERGE: like SQL upsert — creates if not exists, matches if exists.
    - SET: updates properties on matched nodes.
    - MATCH...OPTIONAL MATCH: graph traversal with optional hops.

    Node labels = entity types: (:Person), (:Movie), (:Studio) etc.
    Relationship types are ALL_CAPS: [:DIRECTED], [:ACTED_IN] etc.
    """

    def __init__(self, driver: Driver) -> None:
        self._driver = driver

    def upsert_entity(self, entity: Entity) -> None:
        cypher = f"""
        MERGE (e:{entity.type} {{entity_id: $entity_id}})
        SET e.name = $name,
            e.entity_id = $entity_id,
            e.attributes = $attributes
        """
        with self._driver.session() as session:
            session.run(cypher, entity_id=entity.entity_id, name=entity.name,
                        attributes=str(entity.attributes))

    def upsert_relationship(self, relationship: Relationship) -> None:
        cypher = f"""
        MATCH (src {{entity_id: $source_id}})
        MATCH (tgt {{entity_id: $target_id}})
        MERGE (src)-[r:{relationship.type} {{relationship_id: $relationship_id}}]->(tgt)
        SET r.evidence_chunk_ids = $evidence_chunk_ids
        """
        with self._driver.session() as session:
            session.run(cypher,
                        source_id=relationship.source_id,
                        target_id=relationship.target_id,
                        relationship_id=relationship.relationship_id,
                        evidence_chunk_ids=relationship.evidence_chunk_ids)

    def upsert_community(self, community: Community) -> None:
        cypher = """
        MERGE (c:Community {community_id: $community_id})
        SET c.level = $level,
            c.summary = $summary,
            c.member_entity_ids = $member_entity_ids
        """
        with self._driver.session() as session:
            session.run(cypher,
                        community_id=community.community_id,
                        level=community.level,
                        summary=community.summary,
                        member_entity_ids=community.member_entity_ids)

    def get_neighbors(self, entity_id: str, hops: int = 1) -> list[Entity]:
        cypher = f"""
        MATCH (start {{entity_id: $entity_id}})
        MATCH (start)-[*1..{hops}]-(neighbor)
        WHERE neighbor.entity_id IS NOT NULL
        RETURN DISTINCT neighbor.entity_id AS entity_id,
                        neighbor.name AS name,
                        labels(neighbor)[0] AS type
        LIMIT 50
        """
        with self._driver.session() as session:
            result = session.run(cypher, entity_id=entity_id)
            return [
                Entity(entity_id=r["entity_id"], name=r["name"], type=r["type"])
                for r in result if r["entity_id"]
            ]

    def get_community_summaries(self, top_k: int = 20) -> list[str]:
        cypher = """
        MATCH (c:Community)
        WHERE c.summary IS NOT NULL AND c.summary <> ''
        RETURN c.summary AS summary
        ORDER BY size(c.member_entity_ids) DESC
        LIMIT $top_k
        """
        with self._driver.session() as session:
            result = session.run(cypher, top_k=top_k)
            return [r["summary"] for r in result]
