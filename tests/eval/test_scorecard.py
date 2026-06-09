"""Tests for build_scorecard and render_scorecard."""
import pytest

from graphrag_compare.core.models import Provenance, QueryResult
from graphrag_compare.eval.models import (
    Category,
    EvalQuestion,
    EvalResult,
    JudgeScore,
)
from graphrag_compare.eval.scorecard import WINNER_MARGIN, build_scorecard, render_scorecard


# ── Helpers ────────────────────────────────────────────────────────────────────

def _question(qid="T01", category=Category.A, mode="local") -> EvalQuestion:
    return EvalQuestion(
        question_id=qid,
        question=f"Question {qid}",
        category=category,
        expected_mode=mode,
        ground_truth="Some answer.",
        ground_truth_entities=["EntityA"],
    )


def _result(
    qid: str,
    pipeline: str,
    category: Category = Category.A,
    faithfulness: float = 0.8,
    relevance: float = 0.8,
    latency_ms: float = 100.0,
    tokens_used: int = 400,
    entity_hit_rate: float = 1.0,
    run_id: str = "run-001",
) -> EvalResult:
    return EvalResult(
        result_id=f"{qid}-{pipeline}",
        run_id=run_id,
        timestamp="2026-06-09T00:00:00+00:00",
        question=_question(qid, category),
        query_result=QueryResult(
            answer="test answer",
            provenance=Provenance(chunk_ids=[], entity_ids=[]),
            pipeline=pipeline,
            latency_ms=latency_ms,
            tokens_used=tokens_used,
            context_chunks=[],
        ),
        judge_score=JudgeScore(faithfulness=faithfulness, relevance=relevance),
        entity_hit_rate=entity_hit_rate,
    )


def _make_results(
    n_questions: int = 3,
    pipelines: list[str] | None = None,
    category: Category = Category.A,
) -> list[EvalResult]:
    if pipelines is None:
        pipelines = ["traditional_rag", "graphrag_local"]
    results = []
    for i in range(n_questions):
        for p in pipelines:
            results.append(_result(f"Q{i}", p, category=category))
    return results


# ── build_scorecard ────────────────────────────────────────────────────────────

class TestBuildScorecard:
    def test_raises_on_empty_results(self):
        with pytest.raises(ValueError, match="empty"):
            build_scorecard([])

    def test_returns_scorecard(self):
        from graphrag_compare.eval.models import Scorecard
        sc = build_scorecard(_make_results())
        assert isinstance(sc, Scorecard)

    def test_run_id_preserved(self):
        results = _make_results()
        sc = build_scorecard(results, run_id="my-run")
        assert sc.run_id == "my-run"

    def test_per_category_has_entries(self):
        sc = build_scorecard(_make_results(n_questions=3, category=Category.A))
        assert len(sc.per_category) > 0

    def test_per_category_pipeline_names(self):
        sc = build_scorecard(_make_results())
        pipelines = {m.pipeline for m in sc.per_category}
        assert "traditional_rag" in pipelines
        assert "graphrag_local" in pipelines

    def test_avg_faithfulness_correct(self):
        """Average faithfulness should match the injected values."""
        results = [
            _result("Q0", "traditional_rag", faithfulness=0.6),
            _result("Q1", "traditional_rag", faithfulness=0.8),
        ]
        sc = build_scorecard(results)
        cat_a = next(m for m in sc.per_category if m.pipeline == "traditional_rag")
        assert cat_a.avg_faithfulness == pytest.approx(0.7)

    def test_avg_latency_correct(self):
        results = [
            _result("Q0", "traditional_rag", latency_ms=100.0),
            _result("Q1", "traditional_rag", latency_ms=200.0),
        ]
        sc = build_scorecard(results)
        cat_a = next(m for m in sc.per_category if m.pipeline == "traditional_rag")
        assert cat_a.avg_latency_ms == pytest.approx(150.0)

    def test_overall_faithfulness_keys(self):
        sc = build_scorecard(_make_results())
        assert "traditional_rag" in sc.overall_faithfulness
        assert "graphrag_local" in sc.overall_faithfulness

    def test_cost_comparison_uses_tokens(self):
        results = [
            _result("Q0", "traditional_rag", tokens_used=400),
            _result("Q1", "traditional_rag", tokens_used=600),
        ]
        sc = build_scorecard(results)
        assert sc.cost_comparison["traditional_rag"] == pytest.approx(500.0)

    def test_winner_tie_when_scores_close(self):
        """Two pipelines within WINNER_MARGIN should be TIE."""
        # Both pipelines get same scores → TIE
        results = _make_results()
        sc = build_scorecard(results)
        winner = sc.winner_per_category.get("A", "")
        assert winner == "TIE"

    def test_winner_is_graphrag_when_it_wins_clearly(self):
        """GraphRAG clearly better → winner should not be 'TIE'."""
        results = [
            _result("Q0", "traditional_rag", faithfulness=0.5, relevance=0.5),
            _result("Q1", "traditional_rag", faithfulness=0.5, relevance=0.5),
            _result("Q0", "graphrag_local", faithfulness=0.9, relevance=0.9),
            _result("Q1", "graphrag_local", faithfulness=0.9, relevance=0.9),
        ]
        sc = build_scorecard(results)
        winner = sc.winner_per_category.get("A", "")
        assert "GRAPHRAG_LOCAL" in winner

    def test_multiple_categories(self):
        results = (
            _make_results(n_questions=2, category=Category.A)
            + _make_results(n_questions=2, category=Category.B)
            + _make_results(n_questions=2, category=Category.C)
        )
        sc = build_scorecard(results)
        categories = {m.category for m in sc.per_category}
        assert Category.A in categories
        assert Category.B in categories
        assert Category.C in categories


# ── render_scorecard ───────────────────────────────────────────────────────────

class TestRenderScorecard:
    def test_returns_string(self):
        sc = build_scorecard(_make_results())
        rendered = render_scorecard(sc)
        assert isinstance(rendered, str)

    def test_contains_run_id(self):
        sc = build_scorecard(_make_results(), run_id="test-run-42")
        rendered = render_scorecard(sc)
        assert "test-run-42" in rendered

    def test_contains_pipeline_names(self):
        sc = build_scorecard(_make_results())
        rendered = render_scorecard(sc)
        assert "traditional_rag" in rendered
        assert "graphrag_local" in rendered

    def test_contains_overall_section(self):
        sc = build_scorecard(_make_results())
        rendered = render_scorecard(sc)
        assert "OVERALL" in rendered.upper()

    def test_contains_winner_label(self):
        sc = build_scorecard(_make_results())
        rendered = render_scorecard(sc)
        assert "Winner" in rendered

    def test_multiline_output(self):
        sc = build_scorecard(_make_results())
        rendered = render_scorecard(sc)
        assert len(rendered.splitlines()) > 5
