"""POST /query and GET /query/explain-route."""
from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException

from graphrag_compare.api.deps import get_all_pipelines, get_settings
from graphrag_compare.api.schemas import (
    ProvenanceOut,
    QueryRequest,
    QueryResponse,
    RouteExplainResponse,
)
from graphrag_compare.retrieval.router import RouteMode, explain_route, route

logger = logging.getLogger(__name__)

router = APIRouter()

_VALID_PIPELINES = {"traditional_rag", "graphrag_local", "graphrag_global"}


@router.post("", response_model=QueryResponse, summary="Answer a movie question")
async def query(
    body: QueryRequest,
    pipelines: dict = Depends(get_all_pipelines),
) -> QueryResponse:
    """Answer a natural language question about movies.

    Pipeline selection:
    - `"auto"` (default): the router inspects the question and picks between
      `graphrag_local` (specific entity questions) and `graphrag_global`
      (aggregate/thematic questions). Traditional RAG is never auto-selected —
      it exists for comparison only.
    - Any explicit pipeline name bypasses the router.

    Why not run all three and let the user compare?
    The UI does this via the evaluation endpoint. The query endpoint is the
    "production" path — it gives a single best answer with lowest latency.
    """
    # ── Validate pipeline choice ──────────────────────────────────────────────
    if body.pipeline not in _VALID_PIPELINES and body.pipeline != "auto":
        raise HTTPException(
            status_code=422,
            detail=f"pipeline must be one of {sorted(_VALID_PIPELINES)} or 'auto'",
        )

    # ── Select pipeline ───────────────────────────────────────────────────────
    if body.pipeline == "auto":
        router_decision = route(body.question)
        if router_decision == RouteMode.GLOBAL:
            pipeline_name = "graphrag_global"
        else:
            pipeline_name = "graphrag_local"
    else:
        pipeline_name = body.pipeline
        router_decision = RouteMode.LOCAL  # for route field in response

    if pipeline_name not in pipelines:
        raise HTTPException(
            status_code=503,
            detail=f"Pipeline '{pipeline_name}' is not available on this server.",
        )

    pipeline = pipelines[pipeline_name]

    # ── Run pipeline (sync → thread) ──────────────────────────────────────────
    # Why to_thread?
    # All three pipelines are synchronous (blocking I/O: Neo4j, SQLite, LLM HTTP).
    # Running them directly on the async event loop would block all other requests
    # for the duration. to_thread runs them in a thread-pool executor so the event
    # loop stays responsive.
    try:
        result = await asyncio.to_thread(pipeline.query, body.question)
    except Exception as exc:
        logger.error("Pipeline error [%s]: %s", pipeline_name, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}") from exc

    # ── Build response ────────────────────────────────────────────────────────
    return QueryResponse(
        question=body.question,
        answer=result.answer,
        pipeline_used=result.pipeline,
        route=router_decision.value,
        latency_ms=result.latency_ms,
        tokens_used=result.tokens_used,
        provenance=ProvenanceOut(
            entity_ids=result.provenance.entity_ids,
            relationship_ids=result.provenance.relationship_ids,
            chunk_ids=result.provenance.chunk_ids,
            community_ids=result.provenance.community_ids,
        ),
        context_chunks=result.context_chunks if body.include_context else [],
    )


@router.get("/explain-route", response_model=RouteExplainResponse, summary="Debug routing decision")
async def explain_route_endpoint(question: str) -> RouteExplainResponse:
    """Show which patterns matched and why the router chose LOCAL or GLOBAL.

    Useful during development and for the frontend's routing debug panel.
    """
    if not question.strip():
        raise HTTPException(status_code=422, detail="question must not be empty")

    info = explain_route(question)
    return RouteExplainResponse(
        question=info["question"],
        route=info["route"],
        matched_global_patterns=info["matched_global_patterns"],
        matched_local_patterns=info["matched_local_patterns"],
        proper_nouns_found=info["proper_nouns_found"],
        word_count=info["word_count"],
    )
