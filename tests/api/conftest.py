"""Shared fixtures for API tests.

Why a conftest with a test_app fixture?
- The module-level `app` in app.py uses real Settings (reads .env).
- Tests need a controlled app with FakeLLM, FakeEmbedder, in-memory SQLite.
- We use `create_app(test_settings)` + `TestClient` to get a full ASGI stack
  without any real external dependencies.

Why TestClient (sync) instead of AsyncClient?
- TestClient uses `httpx.Client` under the hood, which is synchronous.
- FastAPI's TestClient correctly runs the lifespan and all async code via
  anyio in a background thread. For unit/integration tests it's simpler than
  setting up an async test context.
"""
from __future__ import annotations

import sqlite3
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from graphrag_compare.config import Settings


@pytest.fixture(scope="session")
def test_settings(tmp_path_factory) -> Settings:
    """Settings that use FakeLLM, FakeEmbedder, and a temp SQLite DB."""
    db_path = str(tmp_path_factory.mktemp("db") / "test.db")
    return Settings(
        llm_provider="fake",
        embedding_provider="fake",
        embedding_dim=16,
        sqlite_path=db_path,
        # Neo4j / Milvus won't be reachable — app falls back to MagicMock
        neo4j_uri="bolt://localhost:9999",
        milvus_host="localhost",
        milvus_port=19999,
    )


@pytest.fixture(scope="session")
def client(test_settings) -> TestClient:
    """A TestClient wired to a fully-started test app.

    scope="session" so the lifespan runs once — Container construction
    (loading sentence-transformers, etc.) is expensive.
    """
    from graphrag_compare.api.app import create_app
    app = create_app(test_settings)
    with TestClient(app) as c:
        yield c
