"""GET /health — liveness check."""
from __future__ import annotations

from fastapi import APIRouter, Depends

from graphrag_compare.api.deps import get_settings
from graphrag_compare.api.schemas import HealthResponse
from graphrag_compare.config import Settings

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Liveness probe.

    Returns 200 when the application is running.
    The llm_provider and embedding_provider fields tell the caller
    whether this instance is using real or fake backends.
    """
    return HealthResponse(
        status="ok",
        version="0.1.0",
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
    )
