from __future__ import annotations

import logging

from neo4j import Driver, GraphDatabase

from graphrag_compare.core.models import Community, Entity, Relationship

logger = logging.getLogger(__name__)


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

    # ------------------------------------------------------------------
    # Bulk read methods — used by GraphBuilder for community detection
    # ------------------------------------------------------------------

    def get_all_entities(self) -> list[Entity]:
        """Return every entity node in the graph.

        Why MATCH (e) WHERE e.entity_id IS NOT NULL?
        Community nodes also live in Neo4j but have no entity_id.
        This filter skips them without needing to enumerate all labels.
        """
        cypher = """
        MATCH (e) WHERE e.entity_id IS NOT NULL
        RETURN e.entity_id AS entity_id,
               e.name      AS name,
               labels(e)[0] AS type
        ORDER BY e.entity_id
        """
        with self._driver.session() as session:
            result = session.run(cypher)
            entities = []
            for r in result:
                if r["entity_id"] and r["type"]:
                    entities.append(Entity(
                        entity_id=r["entity_id"],
                        name=r["name"] or r["entity_id"],
                        type=r["type"],
                    ))
            return entities

    def get_all_relationships(self) -> list[Relationship]:
        """Return every relationship edge in the graph.

        Why exclude Community label edges?
        Community nodes have no meaningful relationships to traverse —
        they are index nodes, not part of the entity graph.
        """
        cypher = """
        MATCH (src)-[r]->(tgt)
        WHERE src.entity_id IS NOT NULL
          AND tgt.entity_id IS NOT NULL
          AND NOT 'Community' IN labels(src)
          AND NOT 'Community' IN labels(tgt)
        RETURN r.relationship_id   AS relationship_id,
               src.entity_id       AS source_id,
               tgt.entity_id       AS target_id,
               type(r)             AS type,
               r.evidence_chunk_ids AS evidence_chunk_ids
        """
        with self._driver.session() as session:
            result = session.run(cypher)
            rels = []
            for r in result:
                if r["relationship_id"] and r["source_id"] and r["target_id"]:
                    rels.append(Relationship(
                        relationship_id=r["relationship_id"],
                        source_id=r["source_id"],
                        target_id=r["target_id"],
                        type=r["type"],
                        evidence_chunk_ids=list(r["evidence_chunk_ids"] or []),
                    ))
            return rels

    def get_entity_by_id(self, entity_id: str) -> Entity | None:
        cypher = """
        MATCH (e {entity_id: $entity_id})
        WHERE e.entity_id IS NOT NULL
        RETURN e.entity_id AS entity_id, e.name AS name, labels(e)[0] AS type
        LIMIT 1
        """
        with self._driver.session() as session:
            result = session.run(cypher, entity_id=entity_id)
            record = result.single()
            if record and record["entity_id"]:
                return Entity(
                    entity_id=record["entity_id"],
                    name=record["name"] or entity_id,
                    type=record["type"],
                )
            return None

    def get_entity_count(self) -> int:
        cypher = "MATCH (e) WHERE e.entity_id IS NOT NULL RETURN count(e) AS n"
        with self._driver.session() as session:
            result = session.run(cypher)
            record = result.single()
            return record["n"] if record else 0

    def get_relationship_count(self) -> int:
        cypher = """
        MATCH (src)-[r]->(tgt)
        WHERE src.entity_id IS NOT NULL AND tgt.entity_id IS NOT NULL
          AND NOT 'Community' IN labels(src)
          AND NOT 'Community' IN labels(tgt)
        RETURN count(r) AS n
        """
        with self._driver.session() as session:
            result = session.run(cypher)
            record = result.single()
            return record["n"] if record else 0

    # ------------------------------------------------------------------
    # Plan 04 — retrieval pipeline support
    # ------------------------------------------------------------------

    def search_entities_by_name(self, query: str, top_k: int = 5) -> list[Entity]:
        """Find entities whose name contains any word from the query.

        Why word-level CONTAINS instead of full-query CONTAINS?
        The query is a natural-language question like "Who directed Inception?".
        Doing toLower(name) CONTAINS toLower(full_query) would match nothing —
        no entity is named "Who directed Inception?". Instead we split on
        whitespace, filter stop-words, and check each significant word.
        This finds "Inception" and "Christopher Nolan" from the question.

        We search all entity types (not just Person/Movie) so studio names,
        character names, and award names are found too.
        """
        if not query.strip():
            return []
        # Extract candidate search terms: words ≥ 3 chars, skip common stop-words
        _STOP = {"who", "what", "when", "where", "which", "how", "did", "does",
                 "the", "and", "for", "was", "were", "are", "with", "has", "have",
                 "been", "film", "movie", "actor", "director", "between", "from"}
        words = [
            w.strip("?.,!\"'") for w in query.split()
            if len(w.strip("?.,!\"'")) >= 3 and w.lower().strip("?.,!\"'") not in _STOP
        ]
        if not words:
            return []

        # Build CONTAINS condition for each word
        conditions = " OR ".join(
            f"toLower(e.name) CONTAINS toLower('{w.replace(chr(39), '')}')"
            for w in words[:6]   # cap at 6 words to keep query manageable
        )
        cypher = f"""
        MATCH (e) WHERE e.entity_id IS NOT NULL AND ({conditions})
        RETURN e.entity_id AS entity_id,
               e.name      AS name,
               labels(e)[0] AS type
        LIMIT $top_k
        """
        with self._driver.session() as session:
            result = session.run(cypher, top_k=top_k)
            entities = []
            for r in result:
                if r["entity_id"] and r["type"]:
                    entities.append(Entity(
                        entity_id=r["entity_id"],
                        name=r["name"] or r["entity_id"],
                        type=r["type"],
                    ))
            return entities

    def get_entity_relationships(self, entity_id: str) -> list[Relationship]:
        """All relationships where this entity appears as source or target.

        Why MATCH (e)-[r]-(other) (undirected)?
        An entity may be the target of some relationships (e.g. a Movie is the
        target of DIRECTED, ACTED_IN) and the source of others (e.g. WON an Award).
        We want all edges for context assembly, regardless of direction.

        Why LIMIT 100?
        Highly-connected entities (e.g. Kevin Bacon in a full Hollywood graph) can
        have thousands of edges. We cap at 100 to prevent unbounded context windows.
        In practice, for a 200-movie corpus, the most connected entity has ~50 edges.
        """
        cypher = """
        MATCH (e {entity_id: $entity_id})-[r]-(other)
        WHERE other.entity_id IS NOT NULL
          AND NOT 'Community' IN labels(other)
        RETURN r.relationship_id   AS relationship_id,
               e.entity_id         AS source_id,
               other.entity_id     AS target_id,
               type(r)             AS type,
               r.evidence_chunk_ids AS evidence_chunk_ids
        LIMIT 100
        """
        with self._driver.session() as session:
            result = session.run(cypher, entity_id=entity_id)
            rels = []
            for r in result:
                if r["relationship_id"]:
                    rels.append(Relationship(
                        relationship_id=r["relationship_id"],
                        source_id=r["source_id"],
                        target_id=r["target_id"],
                        type=r["type"],
                        evidence_chunk_ids=list(r["evidence_chunk_ids"] or []),
                    ))
            return rels
