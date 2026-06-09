"""SQLite adapter for evaluation result persistence.

Row layout mirrors the eval_results table defined in connection.py.
context_chunks is stored as a JSON array so we don't need a join table.

Why denormalise question fields into the eval row?
──────────────────────────────────────────────────
The golden fixtures can change between runs (you might improve wording, add
questions). Storing question text + ground truth at eval time creates a
historical snapshot so you can re-read old run results without requiring the
exact same fixtures file that was active when the run was recorded.
"""
from __future__ import annotations

import json
import sqlite3
from typing import TYPE_CHECKING

from graphrag_compare.core.models import QueryResult
from graphrag_compare.core.models import Provenance

if TYPE_CHECKING:
    pass


# Lazy import to avoid circular dependency between eval and core
def _import_eval_types():  # noqa: ANN201
    from graphrag_compare.eval.models import (  # noqa: PLC0415
        Category,
        EvalQuestion,
        EvalResult,
        JudgeScore,
    )
    return Category, EvalQuestion, EvalResult, JudgeScore


class SQLiteEvalRepository:
    """Reads and writes EvalResult rows to the eval_results table."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    # ── Write ──────────────────────────────────────────────────────────────────

    def save(self, result) -> None:  # result: EvalResult
        """Persist one EvalResult. Uses INSERT OR REPLACE so it is idempotent."""
        self._conn.execute(
            """
            INSERT OR REPLACE INTO eval_results (
                result_id, run_id, timestamp, pipeline,
                question_id, category, question, answer,
                faithfulness, relevance, entity_hit_rate,
                latency_ms, tokens_used, ground_truth, context_chunks
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.result_id,
                result.run_id,
                result.timestamp,
                result.query_result.pipeline,
                result.question.question_id,
                result.question.category.value,
                result.question.question,
                result.query_result.answer,
                result.judge_score.faithfulness,
                result.judge_score.relevance,
                result.entity_hit_rate,
                result.query_result.latency_ms,
                result.query_result.tokens_used,
                result.question.ground_truth,
                json.dumps(result.query_result.context_chunks),
            ),
        )
        self._conn.commit()

    # ── Read ───────────────────────────────────────────────────────────────────

    def get_by_run(self, run_id: str) -> list:  # list[EvalResult]
        """Load all EvalResults for a given run_id, ordered by question_id."""
        rows = self._conn.execute(
            "SELECT * FROM eval_results WHERE run_id = ? ORDER BY question_id",
            (run_id,),
        ).fetchall()
        return [self._row_to_result(r) for r in rows]

    def list_run_ids(self) -> list[str]:
        """Return distinct run_ids, newest timestamp first."""
        rows = self._conn.execute(
            "SELECT DISTINCT run_id FROM eval_results ORDER BY timestamp DESC"
        ).fetchall()
        return [r["run_id"] for r in rows]

    # ── Row → model ────────────────────────────────────────────────────────────

    def _row_to_result(self, row: sqlite3.Row):  # -> EvalResult
        Category, EvalQuestion, EvalResult, JudgeScore = _import_eval_types()

        question = EvalQuestion(
            question_id=row["question_id"],
            question=row["question"],
            category=Category(row["category"]),
            expected_mode="local",          # not stored — caller only needs
            ground_truth=row["ground_truth"] or "",
        )

        context_chunks: list[str] = json.loads(row["context_chunks"] or "[]")

        query_result = QueryResult(
            answer=row["answer"],
            provenance=Provenance(chunk_ids=[], entity_ids=[]),
            pipeline=row["pipeline"],
            latency_ms=row["latency_ms"] or 0.0,
            tokens_used=row["tokens_used"] or 0,
            context_chunks=context_chunks,
        )

        judge_score = JudgeScore(
            faithfulness=row["faithfulness"] or 0.0,
            relevance=row["relevance"] or 0.0,
        )

        return EvalResult(
            result_id=row["result_id"],
            run_id=row["run_id"],
            timestamp=row["timestamp"],
            question=question,
            query_result=query_result,
            judge_score=judge_score,
            entity_hit_rate=row["entity_hit_rate"] or 0.0,
        )
