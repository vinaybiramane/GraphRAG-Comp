"""Evaluation routes: /eval/runs CRUD + scorecard."""
from __future__ import annotations

import asyncio
import logging
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException

from graphrag_compare.api.deps import get_all_pipelines, get_eval_repo, get_settings
from graphrag_compare.api.schemas import (
    EvalResultOut,
    EvalRunDetail,
    EvalRunRequest,
    EvalRunSummary,
    ScorecardResponse,
)
from graphrag_compare.config import Settings

logger = logging.getLogger(__name__)

router = APIRouter()

_VALID_PIPELINES = {"traditional_rag", "graphrag_local", "graphrag_global"}


# ── List runs ─────────────────────────────────────────────────────────────────

@router.get("/runs", response_model=list[EvalRunSummary], summary="List evaluation runs")
async def list_runs(eval_repo=Depends(get_eval_repo)) -> list[EvalRunSummary]:
    """Return a summary of all past evaluation runs, newest first.

    Each summary shows the run_id, timestamp, total result count, and pipelines
    evaluated. Use GET /eval/runs/{run_id} for the full result list.
    """
    run_ids = eval_repo.list_run_ids()
    summaries: list[EvalRunSummary] = []
    for run_id in run_ids:
        results = eval_repo.get_by_run(run_id)
        if not results:
            continue
        pipelines = sorted({r.query_result.pipeline for r in results})
        summaries.append(EvalRunSummary(
            run_id=run_id,
            timestamp=results[0].timestamp,
            total_results=len(results),
            pipelines=pipelines,
        ))
    return summaries


# ── Trigger a new run ─────────────────────────────────────────────────────────

@router.post(
    "/runs",
    response_model=EvalRunSummary,
    status_code=202,
    summary="Trigger a new evaluation run",
)
async def create_run(
    body: EvalRunRequest,
    background_tasks: BackgroundTasks,
    pipelines: dict = Depends(get_all_pipelines),
    eval_repo=Depends(get_eval_repo),
    settings: Settings = Depends(get_settings),
) -> EvalRunSummary:
    """Trigger an evaluation run and return immediately with 202 Accepted.

    Why 202 instead of blocking?
    A full evaluation run (30 questions × 3 pipelines = 90 LLM judge calls)
    takes several minutes with real LLMs. Returning 202 with the run_id lets
    the frontend poll GET /eval/runs/{run_id} for progressive results.

    In the background the run:
    1. Loads golden questions (or dynamic graph questions if use_dynamic=True)
    2. For each question × pipeline: query, judge, persist to SQLite
    3. Results become visible via GET /eval/runs/{run_id} as they accumulate

    The run_id is included in the 202 response so the caller can start polling
    immediately.
    """
    # Validate pipelines
    invalid = set(body.pipelines) - _VALID_PIPELINES
    if invalid:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid pipeline(s): {sorted(invalid)}. "
                   f"Valid: {sorted(_VALID_PIPELINES)}",
        )

    run_id = body.run_id or str(uuid.uuid4())
    selected_pipelines = {k: v for k, v in pipelines.items() if k in body.pipelines}

    if not selected_pipelines:
        raise HTTPException(
            status_code=503,
            detail="None of the requested pipelines are available.",
        )

    # Schedule background execution
    background_tasks.add_task(
        _run_evaluation_background,
        run_id=run_id,
        selected_pipelines=selected_pipelines,
        eval_repo=eval_repo,
        settings=settings,
        limit=body.limit,
        use_dynamic=body.use_dynamic,
    )

    return EvalRunSummary(
        run_id=run_id,
        timestamp="pending",
        total_results=0,
        pipelines=sorted(selected_pipelines),
    )


# ── Get run results ───────────────────────────────────────────────────────────

@router.get(
    "/runs/{run_id}",
    response_model=EvalRunDetail,
    summary="Get all results for an evaluation run",
)
async def get_run(run_id: str, eval_repo=Depends(get_eval_repo)) -> EvalRunDetail:
    """Return the full list of EvalResults for a specific run.

    Returns 404 if the run_id is unknown.
    Results may be incomplete if the run is still in progress (202 was returned).
    """
    results = eval_repo.get_by_run(run_id)
    if not results:
        raise HTTPException(
            status_code=404,
            detail=f"No results found for run_id: {run_id!r}",
        )
    return EvalRunDetail(
        run_id=run_id,
        results=[_to_result_out(r) for r in results],
    )


# ── Scorecard ─────────────────────────────────────────────────────────────────

@router.get(
    "/runs/{run_id}/scorecard",
    response_model=ScorecardResponse,
    summary="Get rendered scorecard for a run",
)
async def get_scorecard(run_id: str, eval_repo=Depends(get_eval_repo)) -> ScorecardResponse:
    """Build and return the evaluation scorecard for a completed run.

    Returns 404 if the run_id is unknown.
    Returns 422 if the run has fewer than 2 results (scorecard requires enough
    data for meaningful averages).
    """
    from graphrag_compare.eval.scorecard import build_scorecard, render_scorecard

    results = eval_repo.get_by_run(run_id)
    if not results:
        raise HTTPException(
            status_code=404,
            detail=f"No results found for run_id: {run_id!r}",
        )
    if len(results) < 2:
        raise HTTPException(
            status_code=422,
            detail="At least 2 results are needed to build a meaningful scorecard.",
        )

    try:
        scorecard = build_scorecard(results, run_id=run_id)
        rendered = render_scorecard(scorecard)
    except Exception as exc:
        logger.error("Scorecard build error [%s]: %s", run_id, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Scorecard error: {exc}") from exc

    return ScorecardResponse(
        run_id=run_id,
        rendered=rendered,
        winner_per_category=scorecard.winner_per_category,
        overall_faithfulness=scorecard.overall_faithfulness,
        overall_relevance=scorecard.overall_relevance,
        cost_comparison=scorecard.cost_comparison,
        latency_comparison=scorecard.latency_comparison,
    )


# ── Background task ────────────────────────────────────────────────────────────

def _run_evaluation_background(
    run_id: str,
    selected_pipelines: dict,
    eval_repo,
    settings: Settings,
    limit: int | None,
    use_dynamic: bool,
) -> None:
    """Execute the evaluation run in a background thread.

    Called via BackgroundTasks — runs after the HTTP response is sent.
    Any exception here is logged but does NOT affect the 202 already returned.
    """
    from graphrag_compare.adapters.llm.fake import FakeLLM
    from graphrag_compare.eval.fixtures import GOLDEN_QUESTIONS
    from graphrag_compare.eval.judge import LLMJudge
    from graphrag_compare.eval.runner import EvaluationRunner

    try:
        logger.info("Background eval: run_id=%s starting", run_id)

        # Questions
        if use_dynamic:
            try:
                from graphrag_compare.eval.generator import DynamicQuestionGenerator
                gen = DynamicQuestionGenerator()
                questions = gen.generate()
            except Exception:
                questions = GOLDEN_QUESTIONS
        else:
            questions = GOLDEN_QUESTIONS

        if limit:
            questions = questions[:limit]

        # Judge — use same LLM as the container
        # For fake provider use FakeLLM; for real provider, we need the container's LLM.
        # The container is not passed here to avoid shared state across threads.
        # In production, re-create a light LLM client for the judge.
        if settings.llm_provider == "fake":
            judge_llm = FakeLLM(responses=[
                "SCORE: 4\nREASON: Background eval run.",
                "SCORE: 3\nREASON: Background eval run.",
            ] * 1000)
        else:
            from graphrag_compare.adapters.llm.anthropic import AnthropicLLM
            judge_llm = AnthropicLLM(
                api_key=settings.anthropic_api_key,
                model=settings.anthropic_model,
            )

        judge = LLMJudge(llm=judge_llm)
        runner = EvaluationRunner(judge=judge, eval_repo=eval_repo)
        results, summary = runner.run(
            questions=questions,
            pipelines=selected_pipelines,
            run_id=run_id,
        )
        logger.info(
            "Background eval: run_id=%s done — %d succeeded, %d failed",
            run_id, summary.succeeded, summary.failed,
        )
    except Exception as exc:
        logger.error("Background eval FAILED [%s]: %s", run_id, exc, exc_info=True)


# ── Conversion helpers ────────────────────────────────────────────────────────

def _to_result_out(result) -> EvalResultOut:
    return EvalResultOut(
        result_id=result.result_id,
        run_id=result.run_id,
        question_id=result.question.question_id,
        question=result.question.question,
        category=result.question.category.value,
        pipeline=result.query_result.pipeline,
        answer=result.query_result.answer,
        faithfulness=result.judge_score.faithfulness,
        relevance=result.judge_score.relevance,
        entity_hit_rate=result.entity_hit_rate,
        latency_ms=result.query_result.latency_ms,
        tokens_used=result.query_result.tokens_used,
        ground_truth=result.question.ground_truth,
    )
