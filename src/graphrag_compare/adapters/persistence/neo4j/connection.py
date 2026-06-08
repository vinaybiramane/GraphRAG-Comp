from __future__ import annotations

from neo4j import GraphDatabase, Driver


def connect(uri: str, user: str, password: str) -> Driver:
    """Open a Neo4j bolt connection.

    Uses the bolt protocol (binary, efficient) rather than HTTP.
    Driver is long-lived — create once, reuse across the ingestion run.
    """
    return GraphDatabase.driver(uri, auth=(user, password))
