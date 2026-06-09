"""Tests for SQLiteEvalRepository — save, get_by_run, list_run_ids."""
import sqlite3

import pytest

from graphrag_compare.adapters.persistence.sqlite.connection import connect
from graphrag_compare.adapters.persistence.sqlite.eval import SQLiteEvalRepository
from graphrag_compare.core.models import Provenance, QueryResult
from graphrag_compare.eval.models import (
    Category,
    EvalQuestion,
    EvalResult,
    JudgeScore,
)


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def repo(tmp_path) -> SQLiteEvalRepository:
    conn = connect(str(tmp_path / "test_eval.db"))
    return SQLiteEvalRepository(conn)


def _question(qid="E01", category=Category.A) -> EvalQuestion:
    return EvalQuestion(
        question_id=qid,
        question="Who directed Inception?",
        category=category,
        expected_mode="local",
        ground_truth="Christopher Nolan directed Inception.",
        ground_truth_entities=["Christopher Nolan"],
    )


def _eval_result(
    qid="E01",
    run_id="run-001",
    pipeline="traditional_rag",
    faithfulness=0.8,
    relevance=0.8,
    entity_hit_rate=1.0,
    context_chunks=None,
) -> EvalResult:
    return EvalResult.create(
        run_id=run_id,
        question=_question(qid),
        query_result=QueryResult(
            answer="Christopher Nolan directed Inception.",
            provenance=Provenance(chunk_ids=["c1"], entity_ids=[]),
            pipeline=pipeline,
            latency_ms=120.0,
            tokens_used=350,
            context_chunks=context_chunks or ["Nolan directed it in 2010."],
        ),
        judge_score=JudgeScore(
            faithfulness=faithfulness,
            relevance=relevance,
            reasoning="Test reasoning.",
        ),
        entity_hit_rate=entity_hit_rate,
    )


# ── Tests ──────────────────────────────────────────────────────────────────────

class TestSQLiteEvalRepository:
    def test_save_and_retrieve_by_run(self, repo):
        result = _eval_result(run_id="run-001")
        repo.save(result)
        loaded = repo.get_by_run("run-001")
        assert len(loaded) == 1

    def test_loaded_result_has_correct_answer(self, repo):
        repo.save(_eval_result())
        loaded = repo.get_by_run("run-001")[0]
        assert "Nolan" in loaded.query_result.answer or "Inception" in loaded.query_result.answer

    def test_loaded_result_has_correct_pipeline(self, repo):
        repo.save(_eval_result(pipeline="graphrag_local"))
        loaded = repo.get_by_run("run-001")[0]
        assert loaded.query_result.pipeline == "graphrag_local"

    def test_loaded_faithfulness(self, repo):
        repo.save(_eval_result(faithfulness=0.6))
        loaded = repo.get_by_run("run-001")[0]
        assert loaded.judge_score.faithfulness == pytest.approx(0.6)

    def test_loaded_relevance(self, repo):
        repo.save(_eval_result(relevance=0.4))
        loaded = repo.get_by_run("run-001")[0]
        assert loaded.judge_score.relevance == pytest.approx(0.4)

    def test_loaded_entity_hit_rate(self, repo):
        repo.save(_eval_result(entity_hit_rate=0.75))
        loaded = repo.get_by_run("run-001")[0]
        assert loaded.entity_hit_rate == pytest.approx(0.75)

    def test_context_chunks_round_trip(self, repo):
        repo.save(_eval_result(context_chunks=["chunk one", "chunk two"]))
        loaded = repo.get_by_run("run-001")[0]
        assert loaded.query_result.context_chunks == ["chunk one", "chunk two"]

    def test_get_by_run_returns_correct_run_only(self, repo):
        repo.save(_eval_result(qid="E01", run_id="run-A"))
        repo.save(_eval_result(qid="E02", run_id="run-B"))
        results = repo.get_by_run("run-A")
        assert len(results) == 1
        assert results[0].run_id == "run-A"

    def test_get_by_run_multiple_results(self, repo):
        for qid in ["E01", "E02", "E03"]:
            repo.save(_eval_result(qid=qid, run_id="run-multi"))
        results = repo.get_by_run("run-multi")
        assert len(results) == 3

    def test_save_is_idempotent(self, repo):
        """Saving the same result twice should not duplicate the row."""
        result = _eval_result()
        repo.save(result)
        repo.save(result)  # same result_id
        loaded = repo.get_by_run("run-001")
        assert len(loaded) == 1

    def test_list_run_ids_empty(self, repo):
        assert repo.list_run_ids() == []

    def test_list_run_ids_returns_all(self, repo):
        repo.save(_eval_result(qid="E01", run_id="run-X"))
        repo.save(_eval_result(qid="E02", run_id="run-Y"))
        run_ids = repo.list_run_ids()
        assert set(run_ids) == {"run-X", "run-Y"}

    def test_get_by_run_empty_when_no_results(self, repo):
        results = repo.get_by_run("nonexistent-run")
        assert results == []
