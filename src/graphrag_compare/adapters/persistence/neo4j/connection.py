from __future__ import annotations

import logging

from neo4j import GraphDatabase, Driver

logger = logging.getLogger(__name__)

# Labels that represent domain entities (not graph-internal nodes like Community)
_ENTITY_LABELS = ("Person", "Movie", "Studio", "Genre", "Character", "Award")


def connect(uri: str, user: str, password: str) -> Driver:
    """Open a Neo4j bolt connection.

    Uses the bolt protocol (binary, efficient) rather than HTTP.
    Driver is long-lived — create once, reuse across the ingestion run.
    """
    return GraphDatabase.driver(uri, auth=(user, password))


def ensure_indexes(driver: Driver) -> None:
    """Create performance indexes if they do not yet exist.

    Why call this separately from connect()?
    - Index creation requires a write session and takes a few ms.
    - Tests that mock the driver don't need to run DDL.
    - Called explicitly from CLI scripts before heavy ingestion/query work.

    Why RANGE indexes on entity_id?
    - Every upsert_relationship fires two MATCH lookups by entity_id.
    - Without an index Neo4j does a full node scan for each lookup.
    - With 6000+ entity nodes that is ~12,000 full scans per document.
    - RANGE index makes each lookup O(log n).

    Why entity_id on every label separately?
    - Neo4j 5.x does not support a single multi-label index in one statement.
    - Each label gets its own index; Neo4j picks the right one at query time.
    """
    with driver.session() as session:
        for label in _ENTITY_LABELS:
            idx_name = f"idx_{label.lower()}_entity_id"
            cypher = (
                f"CREATE INDEX {idx_name} IF NOT EXISTS "
                f"FOR (e:{label}) ON (e.entity_id)"
            )
            session.run(cypher)
            logger.debug("Ensured index: %s", idx_name)

        # Name index for text-based entity resolution (e.g. "find Person named Nolan")
        for label in _ENTITY_LABELS:
            idx_name = f"idx_{label.lower()}_name"
            cypher = (
                f"CREATE INDEX {idx_name} IF NOT EXISTS "
                f"FOR (e:{label}) ON (e.name)"
            )
            session.run(cypher)
            logger.debug("Ensured index: %s", idx_name)

    logger.info("Neo4j indexes verified for labels: %s", _ENTITY_LABELS)
