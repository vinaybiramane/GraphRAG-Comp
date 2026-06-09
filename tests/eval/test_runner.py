"""Tests for EvaluationRunner — orchestration, entity hit rate, error handling."""
from unittest.mock import MagicMock

import pytest

from graphrag_compare.adapters.llm.fake import FakeLLM
from graphrag_compare.core.models import Provenance, QueryResult
from graphrag_compare.eval.judge import LLMJudge
from graphrag_compare.eval.models import Category, EvalQuestion, EvalResult
from graphrag_compare.eval.runner import EvaluationRunner, RunSummary, _compute_entity_hit_rate


# ── Helpers ────────────────────────────────────────────────────────────────────

def _question(
    qid="T01",
    text="Who directed Inception?",
    category=Category.A,
    entities=None,
) -> EvalQuestion:
    return EvalQuestion(
        question_id=qid,
        question=text,
        category=category,
        expected_mode="local",
        ground_truth="Christopher Nolan.",
        ground_truth_entities=entities if entities is not None else ["Christopher Nolan"],
    )


def _mock_pipeline(answer="Christopher Nolan directed Inception.") -> object:
    """A fake RetrievalPipeline that always returns the same answer."""
    pipeline = MagicMock()
    pipeline.query.return_value = QueryResult(
        answer=answer,
        provenance=Provenance(chunk_ids=["c1"], entity_ids=[]),
        pipeline="fake_pipeline",
        latency_ms=100.0,
        tokens_used=50,
        context_chunks=["Nolan directed Inception in 2010."],
    )
    return pipeline


def _judge(faithfulness_score=4, relevance_score=4) -> LLMJudge:
    """Build a judge that returns predetermined scores."""
    llm = FakeLLM(responses=[
        f"SCORE: {faithfulness_score}\nREASON: F reason.",
        f"SCORE: {relevance_score}\nREASON: R reason.",
    ] * 20)  # enough for multiple calls
    return LLMJudge(llm=llm)


def _runner(judge=None, eval_repo=None) -> EvaluationRunner:
    return EvaluationRunner(judge=judge or _judge(), eval_repo=eval_repo)


# ── Entity hit rate unit tests ─────────────────────────────────────────────────

class TestEntityHitRate:
    def test_all_entities_found(self):
        rate = _compute_entity_hit_rate(
            answer="Christopher Nolan directed Inception.",
            entities=["Christopher Nolan", "Inception"],
        )
        assert rate == pytest.approx(1.0)

    def test_no_entities_found(self):
        rate = _compute_entity_hit_rate(
            answer="Someone made a film.",
            entities=["Christopher Nolan", "Inception"],
        )
        assert rate == pytest.approx(0.0)

    def test_partial_hit(self):
        rate = _compute_entity_hit_rate(
            answer="Christopher Nolan directed a film.",
            entities=["Christopher Nolan", "Inception"],
        )
        assert rate == pytest.approx(0.5)

    def test_empty_entities_returns_1(self):
        """Negative questions have no expected entities — default to 1.0."""
        rate = _compute_entity_hit_rate(
            answer="This film does not exist.",
            entities=[],
        )
        assert rate == pytest.approx(1.0)

    def test_case_insensitive(self):
        rate = _compute_entity_hit_rate(
            answer="nolan directed inception",
            entities=["Christopher Nolan", "Inception"],
        )
        # "nolan" matches "Christopher Nolan" by substring
        assert rate > 0.0

    def test_substring_match(self):
        """Partial entity name still counts (Nolan found in Christopher Nolan answer)."""
        rate = _compute_entity_hit_rate(
            answer="Christopher Nolan did it",
            entities=["Nolan"],
        )
        assert rate == pytest.approx(1.0)


# ── EvaluationRunner tests ─────────────────────────────────────────────────────

class TestEvaluationRunner:
    def test_returns_results_and_summary(self):
        questions = [_question("Q1"), _question("Q2")]
        pipeline = _mock_pipeline()
        results, summary = _runner().run(
            questions=questions,
            pipelines={"fake": pipeline},
        )
        assert len(results) == 2
        assert isinstance(summary, RunSummary)

    def test_one_question_one_pipeline_one_result(self):
        results, summary = _runner().run(
            questions=[_question("Q1")],
            pipelines={"fake": _mock_pipeline()},
        )
        assert len(results) == 1
        assert summary.total == 1
        assert summary.succeeded == 1
        assert summary.failed == 0

    def test_n_questions_times_m_pipelines(self):
        questions = [_question(f"Q{i}") for i in range(3)]
        results, summary = _runner().run(
            questions=questions,
            pipelines={"p1": _mock_pipeline(), "p2": _mock_pipeline()},
        )
        assert len(results) == 6
        assert summary.total == 6

    def test_result_has_run_id(self):
        results, summary = _runner().run(
            questions=[_question()],
            pipelines={"fake": _mock_pipeline()},
            run_id="test-run-001",
        )
        assert results[0].run_id == "test-run-001"
        assert summary.run_id == "test-run-001"

    def test_result_is_eval_result(self):
        results, _ = _runner().run(
            questions=[_question()],
            pipelines={"fake": _mock_pipeline()},
        )
        assert isinstance(results[0], EvalResult)

    def test_entity_hit_rate_computed(self):
        """entity_hit_rate should be 1.0 when entity appears in answer."""
        results, _ = _runner().run(
            questions=[_question(entities=["Nolan"])],
            pipelines={"fake": _mock_pipeline(answer="Christopher Nolan directed it.")},
        )
        assert results[0].entity_hit_rate == pytest.approx(1.0)

    def test_run_id_auto_generated_when_none(self):
        results, summary = _runner().run(
            questions=[_question()],
            pipelines={"fake": _mock_pipeline()},
        )
        assert summary.run_id != ""
        assert results[0].run_id == summary.run_id

    def test_eval_repo_save_called(self):
        eval_repo = MagicMock()
        _runner(eval_repo=eval_repo).run(
            questions=[_question("Q1"), _question("Q2")],
            pipelines={"fake": _mock_pipeline()},
        )
        assert eval_repo.save.call_count == 2

    def test_pipeline_error_increments_failed(self):
        """When a pipeline raises, that evaluation should be counted as failed."""
        bad_pipeline = MagicMock()
        bad_pipeline.query.side_effect = RuntimeError("Neo4j down")
        results, summary = _runner().run(
            questions=[_question()],
            pipelines={"bad": bad_pipeline},
        )
        assert summary.failed == 1
        assert summary.succeeded == 0
        assert len(results) == 0

    def test_partial_failure_does_not_abort(self):
        """One failing pipeline should not prevent the other from completing."""
        good_pipeline = _mock_pipeline()
        bad_pipeline = MagicMock()
        bad_pipeline.query.side_effect = RuntimeError("error")
        results, summary = _runner().run(
            questions=[_question()],
            pipelines={"good": good_pipeline, "bad": bad_pipeline},
        )
        assert summary.succeeded == 1
        assert summary.failed == 1
