"""Evaluation runner — orchestrates pipelines over a question set.

Responsibility:
  For each question × pipeline combination:
    1. Run pipeline.query(question) → QueryResult
    2. Score with LLM judge → JudgeScore
    3. Compute entity_hit_rate from ground_truth_entities
    4. Build EvalResult and optionally persist it
    5. Return all results

Design notes:
─────────────
- The runner is a thin orchestrator. It knows nothing about how pipelines or the
  judge work internally — it just wires them together.

- entity_hit_rate uses case-insensitive substring matching ("Nolan" found in
  "Christopher Nolan directed…"). This is deliberately generous: we want to
  credit answers that contain the entity even if not as a standalone word.

- Errors in one (question, pipeline) pair are caught and logged — the runner
  continues rather than aborting the whole run. Partial results are still useful.

- If eval_repo is None, results are only returned in memory (dry-run mode).
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

from graphrag_compare.eval.judge import LLMJudge
from graphrag_compare.eval.models import EvalQuestion, EvalResult

logger = logging.getLogger(__name__)


@dataclass
class RunSummary:
    """Brief stats printed after a run completes."""
    run_id: str
    total: int
    succeeded: int
    failed: int


class EvaluationRunner:
    """Runs a set of questions through one or more retrieval pipelines.

    Parameters
    ----------
    judge:
        LLMJudge instance used to score every (question, answer) pair.
    eval_repo:
        Optional. If provided, each EvalResult is persisted immediately after
        scoring so partial runs survive crashes. Pass None for dry-run / tests.
    """

    def __init__(
        self,
        judge: LLMJudge,
        eval_repo=None,  # SQLiteEvalRepository | None
    ) -> None:
        self._judge = judge
        self._eval_repo = eval_repo

    def run(
        self,
        questions: list[EvalQuestion],
        pipelines: dict[str, object],  # dict[str, RetrievalPipeline]
        run_id: str | None = None,
    ) -> tuple[list[EvalResult], RunSummary]:
        """Evaluate all questions against all pipelines.

        Returns a flat list of EvalResult (one per question × pipeline) plus
        a RunSummary with counts.

        Parameters
        ----------
        questions:
            List of EvalQuestion instances to evaluate.
        pipelines:
            Mapping of pipeline_name → RetrievalPipeline instance.
            Names must match the pipeline field in QueryResult.
        run_id:
            Optional run identifier. If not provided, a UUID is generated.
            Use a human-readable string like "2026-06-09-baseline" for reports.
        """
        if run_id is None:
            run_id = str(uuid.uuid4())

        results: list[EvalResult] = []
        failed = 0

        total = len(questions) * len(pipelines)
        logger.info(
            "EvaluationRunner: run_id=%s | %d questions × %d pipelines = %d evaluations",
            run_id, len(questions), len(pipelines), total,
        )

        for question in questions:
            for pipeline_name, pipeline in pipelines.items():
                try:
                    result = self._evaluate_one(run_id, question, pipeline_name, pipeline)
                    results.append(result)
                    if self._eval_repo is not None:
                        self._eval_repo.save(result)
                    logger.debug(
                        "  [%s/%s] F=%.2f R=%.2f ehr=%.2f",
                        question.question_id,
                        pipeline_name,
                        result.judge_score.faithfulness,
                        result.judge_score.relevance,
                        result.entity_hit_rate,
                    )
                except Exception as exc:
                    failed += 1
                    logger.error(
                        "EvaluationRunner: FAILED [%s/%s]: %s",
                        question.question_id,
                        pipeline_name,
                        exc,
                        exc_info=True,
                    )

        summary = RunSummary(
            run_id=run_id,
            total=total,
            succeeded=len(results),
            failed=failed,
        )
        logger.info(
            "EvaluationRunner: done — %d succeeded, %d failed",
            summary.succeeded, summary.failed,
        )
        return results, summary

    # ── Internal ──────────────────────────────────────────────────────────────

    def _evaluate_one(
        self,
        run_id: str,
        question: EvalQuestion,
        pipeline_name: str,
        pipeline,
    ) -> EvalResult:
        # Step 1: run the retrieval pipeline
        query_result = pipeline.query(question.question)

        # Step 2: LLM judge
        judge_score = self._judge.score(question, query_result)

        # Step 3: entity hit rate
        entity_hit_rate = _compute_entity_hit_rate(
            answer=query_result.answer,
            entities=question.ground_truth_entities,
        )

        # Step 4: assemble EvalResult
        return EvalResult.create(
            run_id=run_id,
            question=question,
            query_result=query_result,
            judge_score=judge_score,
            entity_hit_rate=entity_hit_rate,
        )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _compute_entity_hit_rate(answer: str, entities: list[str]) -> float:
    """Fraction of ground_truth_entities that appear (case-insensitive) in answer.

    Why substring matching?
    Exact-match would miss "Nolan" when the answer says "Christopher Nolan".
    Substring is the right tradeoff for entity mention checking.

    Edge case: if there are no expected entities (e.g., negative questions), we
    return 1.0 — the test is abstention, and the answer CAN'T have entity hits.
    """
    if not entities:
        return 1.0
    answer_lower = answer.lower()
    hits = sum(1 for e in entities if e.lower() in answer_lower)
    return hits / len(entities)
