"""FastAPI application factory.

Usage:
    # Production (uvicorn entry point)
    uvicorn graphrag_compare.api.app:app

    # Tests (override settings)
    from graphrag_compare.api.app import create_app
    app = create_app(settings)
    client = TestClient(app)

Why a factory?
──────────────
The module-level `app` instance is built from real environment Settings.
Tests call `create_app(test_settings)` to inject fakes without affecting the
module-level instance. This avoids global state mutation during testing.

Why lifespan instead of @app.on_event("startup")?
─────────────────────────────────────────────────
`on_event` is deprecated since FastAPI 0.95. The lifespan context manager is
the current recommended pattern: it groups startup + shutdown together, makes
teardown guaranteed (the `finally` block), and is compatible with pytest-asyncio.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from graphrag_compare.config import Settings


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build Container on startup, tear it down on shutdown."""
    from graphrag_compare.container import Container  # lazy import

    settings: Settings = app.state.settings
    container = Container(settings)
    app.state.container = container

    # Build pipeline singletons once — they're expensive (model loading etc.)
    app.state.pipelines = _build_pipelines(container, settings)

    try:
        yield
    finally:
        container.close()


def _build_pipelines(container, settings: Settings) -> dict:
    """Construct all three retrieval pipelines using Container adapters.

    Why build at startup?
    Pipeline construction is expensive:
    - TraditionalRAG and GraphRAGLocal need a vector store connection
    - GraphRAGGlobal needs a Neo4j connection
    - Sentence-transformer models are loaded once and kept in memory

    Building once at startup means each query request just calls .query()
    without paying the construction cost again.
    """
    from graphrag_compare.retrieval.traditional import TraditionalRAGPipeline
    from graphrag_compare.retrieval.graphrag_local import GraphRAGLocalSearch
    from graphrag_compare.retrieval.graphrag_global import GraphRAGGlobalSearch

    vector_repo = _safe_vector_repo(settings)
    graph_repo = _safe_graph_repo(settings)

    return {
        "traditional_rag": TraditionalRAGPipeline(
            chunk_repo=container.chunks,
            vector_repo=vector_repo,
            embedder=container.embedder,
            llm=container.llm,
        ),
        "graphrag_local": GraphRAGLocalSearch(
            graph_repo=graph_repo,
            chunk_repo=container.chunks,
            vector_repo=vector_repo,
            embedder=container.embedder,
            llm=container.llm,
        ),
        "graphrag_global": GraphRAGGlobalSearch(
            graph_repo=graph_repo,
            llm=container.llm,
        ),
    }


def _safe_vector_repo(settings: Settings):
    """Build Milvus repo, fall back to a MagicMock if unavailable."""
    try:
        from graphrag_compare.adapters.persistence.milvus.vectors import MilvusVectorRepository
        return MilvusVectorRepository(
            host=settings.milvus_host,
            port=settings.milvus_port,
            collection_name=getattr(settings, "milvus_collection", "graphrag_chunks"),
            dimension=settings.embedding_dim,
        )
    except Exception:
        from unittest.mock import MagicMock
        repo = MagicMock()
        repo.search.return_value = []
        return repo


def _safe_graph_repo(settings: Settings):
    """Build Neo4j repo, fall back to a MagicMock if unavailable.

    Why verify_connectivity()?
    GraphDatabase.driver() is lazy — it does NOT open a socket until you run
    a query. Without verify_connectivity() the except block is never reached
    and the pipeline gets a driver that will fail on the first real query.
    verify_connectivity() eagerly checks reachability so we can catch the
    failure here and return a MagicMock stub instead.
    """
    try:
        from graphrag_compare.adapters.persistence.neo4j.connection import connect as neo4j_connect
        from graphrag_compare.adapters.persistence.neo4j.graph import Neo4jGraphRepository
        driver = neo4j_connect(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
        driver.verify_connectivity()   # ← raises ServiceUnavailable if down
        return Neo4jGraphRepository(driver)
    except Exception:
        import logging
        logging.getLogger(__name__).warning(
            "Neo4j unavailable at %s — using empty stub graph_repo", settings.neo4j_uri
        )
        from unittest.mock import MagicMock
        repo = MagicMock()
        repo.search_entities_by_name.return_value = []
        repo.get_neighbors.return_value = []
        repo.get_entity_relationships.return_value = []
        repo.get_community_summaries.return_value = []
        return repo


def create_app(settings: Settings | None = None) -> FastAPI:
    """FastAPI application factory.

    Parameters
    ----------
    settings:
        Configuration. Defaults to reading from environment / .env file.
        Pass a custom Settings instance in tests to inject fake providers.
    """
    if settings is None:
        settings = Settings()

    app = FastAPI(
        title="GraphRAG Compare",
        description=(
            "Compare GraphRAG (local + global) against traditional RAG "
            "on a movie knowledge graph. POC / learning asset."
        ),
        version="0.1.0",
        lifespan=_lifespan,
    )

    # Store settings so lifespan can access them
    app.state.settings = settings

    # CORS — open for the frontend dev server (localhost:3000 / :5173)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://localhost:5173", "*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routers
    from graphrag_compare.api.routes.health import router as health_router
    from graphrag_compare.api.routes.query import router as query_router
    from graphrag_compare.api.routes.eval import router as eval_router

    app.include_router(health_router)
    app.include_router(query_router, prefix="/query", tags=["query"])
    app.include_router(eval_router, prefix="/eval", tags=["eval"])

    return app


# Module-level instance for uvicorn
app = create_app()
