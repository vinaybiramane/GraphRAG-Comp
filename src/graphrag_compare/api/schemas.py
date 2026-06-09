"""HTTP request/response schemas for the GraphRAG Compare API.

Why separate from core models?
───────────────────────────────
Internal models (QueryResult, EvalResult) are implementation-level — they carry
fields like `context_chunks` that are internal audit trails, and use internal
naming conventions. API schemas are the public contract exposed to the frontend
and any API consumers. They:

1. Control exactly what the frontend sees (no leaking internal fields)
2. Can be versioned independently of internal models
3. Include API-specific fields (request_id, route_debug)
4. Are documented via Pydantic Field descriptions → automatic OpenAPI docs

Conversion: internal model → schema happens in the route handlers, not here.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


# ── Query ─────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """POST /query request body."""

    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="The natural language question to answer.",
        examples=["Who directed Inception?"],
    )
    pipeline: str = Field(
        default="auto",
        description=(
            "Which pipeline to use. "
            "'auto' lets the router decide based on question type. "
            "'traditional_rag' | 'graphrag_local' | 'graphrag_global' for explicit control."
        ),
    )
    include_context: bool = Field(
        default=False,
        description="If true, include the raw context chunks in the response.",
    )


class ProvenanceOut(BaseModel):
    """Lightweight provenance summary returned to the frontend."""
    entity_ids: list[str]
    relationship_ids: list[str]
    chunk_ids: list[str]
    community_ids: list[str]


class QueryResponse(BaseModel):
    """POST /query response body."""
    question: str
    answer: str
    pipeline_used: str = Field(description="Which pipeline actually answered — useful when pipeline='auto'.")
    route: str = Field(description="Router decision: 'local' or 'global'.")
    latency_ms: float
    tokens_used: int
    provenance: ProvenanceOut
    context_chunks: list[str] = Field(
        default_factory=list,
        description="Only populated when include_context=true in the request.",
    )


class RouteExplainResponse(BaseModel):
    """GET /query/explain-route response."""
    question: str
    route: str
    matched_global_patterns: list[str]
    matched_local_patterns: list[str]
    proper_nouns_found: list[str]
    word_count: int


# ── Evaluation ────────────────────────────────────────────────────────────────

class EvalRunRequest(BaseModel):
    """POST /eval/runs request body."""
    run_id: str | None = Field(
        default=None,
        description="Optional human-readable run identifier. Auto-generated if omitted.",
        examples=["2026-06-09-baseline"],
    )
    pipelines: list[str] = Field(
        default=["traditional_rag", "graphrag_local", "graphrag_global"],
        description="Which pipelines to include in this run.",
    )
    limit: int | None = Field(
        default=None,
        description="Evaluate only the first N questions. Useful for quick smoke tests.",
        ge=1,
        le=100,
    )
    use_dynamic: bool = Field(
        default=False,
        description="Generate questions dynamically from the live graph instead of golden fixtures.",
    )


class EvalRunSummary(BaseModel):
    """Lightweight summary of one evaluation run — shown in the run list."""
    run_id: str
    timestamp: str
    total_results: int
    pipelines: list[str]


class EvalResultOut(BaseModel):
    """One (question, pipeline) evaluation result."""
    result_id: str
    run_id: str
    question_id: str
    question: str
    category: str
    pipeline: str
    answer: str
    faithfulness: float
    relevance: float
    entity_hit_rate: float
    latency_ms: float
    tokens_used: int
    ground_truth: str


class EvalRunDetail(BaseModel):
    """GET /eval/runs/{run_id} response — full results list."""
    run_id: str
    results: list[EvalResultOut]


class ScorecardResponse(BaseModel):
    """GET /eval/runs/{run_id}/scorecard response."""
    run_id: str
    rendered: str = Field(description="Human-readable ASCII scorecard table.")
    winner_per_category: dict[str, str]
    overall_faithfulness: dict[str, float]
    overall_relevance: dict[str, float]
    cost_comparison: dict[str, float]
    latency_comparison: dict[str, float]


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    llm_provider: str
    embedding_provider: str
