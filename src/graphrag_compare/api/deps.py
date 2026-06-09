"""FastAPI dependency injection.

Why dependency functions instead of direct app.state access?
─────────────────────────────────────────────────────────────
1. Testability: tests can override `app.dependency_overrides[get_pipeline]`
   to inject a fake pipeline without rebuilding the whole app.
2. Clarity: route handlers declare their dependencies explicitly —
   `pipeline: RetrievalPipeline = Depends(get_pipeline("traditional_rag"))`
   reads as documentation, not magic.
3. Lazy binding: FastAPI resolves Depends at request time, so the dependency
   always gets the current `request.app.state` (which is set by lifespan).

Pattern used:
   `get_pipeline(name)` returns a *factory* — a function that FastAPI calls
   with the Request object to extract the pipeline from app.state. This is
   the "dependency factory" pattern for parameterised deps.
"""
from __future__ import annotations

from typing import Callable

from fastapi import HTTPException, Request

from graphrag_compare.config import Settings
from graphrag_compare.container import Container


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_container(request: Request) -> Container:
    return request.app.state.container


def get_pipeline(name: str) -> Callable:
    """Return a FastAPI dependency that extracts a named pipeline from app.state.

    Usage in a route:
        @router.post("/")
        async def query(pipeline = Depends(get_pipeline("traditional_rag"))):
            result = await asyncio.to_thread(pipeline.query, question)
    """
    def _dep(request: Request):
        pipelines: dict = request.app.state.pipelines
        if name not in pipelines:
            raise HTTPException(
                status_code=503,
                detail=f"Pipeline '{name}' is not available.",
            )
        return pipelines[name]
    return _dep


def get_all_pipelines(request: Request) -> dict:
    """Return the full pipeline dict — used by /query with pipeline='auto'."""
    return request.app.state.pipelines


def get_eval_repo(request: Request):
    """Return the SQLiteEvalRepository from Container."""
    from graphrag_compare.adapters.persistence.sqlite.eval import SQLiteEvalRepository
    container: Container = request.app.state.container
    return SQLiteEvalRepository(container._conn)
