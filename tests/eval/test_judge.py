"""Tests for LLMJudge — score parsing, prompt building, and score normalization."""
import pytest

from graphrag_compare.adapters.llm.fake import FakeLLM
from graphrag_compare.core.models import Provenance, QueryResult
from graphrag_compare.eval.judge import LLMJudge, _parse_score_and_reason
from graphrag_compare.eval.models import Category, EvalQuestion, JudgeScore


# ── Helpers ────────────────────────────────────────────────────────────────────

def _question(qid="T01", text="Who directed Inception?") -> EvalQuestion:
    return EvalQuestion(
        question_id=qid,
        question=text,
        category=Category.A,
        expected_mode="local",
        ground_truth="Christopher Nolan.",
        ground_truth_entities=["Christopher Nolan"],
    )


def _query_result(answer="Christopher Nolan directed Inception.", chunks=None) -> QueryResult:
    return QueryResult(
        answer=answer,
        provenance=Provenance(chunk_ids=["c1"], entity_ids=[]),
        pipeline="traditional_rag",
        latency_ms=50.0,
        tokens_used=100,
        context_chunks=chunks or ["Christopher Nolan directed Inception in 2010."],
    )


def _judge_with_responses(*responses: str) -> LLMJudge:
    llm = FakeLLM(responses=list(responses))
    return LLMJudge(llm=llm)


# ── Score parsing unit tests ───────────────────────────────────────────────────

class TestParseScoreAndReason:
    def test_parses_well_formed_response(self):
        text = "SCORE: 4\nREASON: The answer stays grounded in the context."
        score, reason = _parse_score_and_reason(text)
        assert score == pytest.approx(0.80)
        assert "grounded" in reason

    def test_normalises_score_to_0_to_1(self):
        for raw in range(1, 6):
            text = f"SCORE: {raw}\nREASON: test"
            score, _ = _parse_score_and_reason(text)
            assert score == pytest.approx(raw / 5.0)

    def test_score_5_gives_1_0(self):
        score, _ = _parse_score_and_reason("SCORE: 5\nREASON: perfect")
        assert score == pytest.approx(1.0)

    def test_score_1_gives_0_2(self):
        score, _ = _parse_score_and_reason("SCORE: 1\nREASON: hallucination")
        assert score == pytest.approx(0.2)

    def test_case_insensitive_score(self):
        score, _ = _parse_score_and_reason("score: 3\nreason: ok")
        assert score == pytest.approx(0.6)

    def test_reason_extracted(self):
        _, reason = _parse_score_and_reason("SCORE: 4\nREASON: Well grounded answer.")
        assert reason == "Well grounded answer."

    def test_fallback_digit_extraction(self):
        """When no SCORE: line, fall back to first standalone digit."""
        score, _ = _parse_score_and_reason("I would give this a 4 out of 5.")
        assert score == pytest.approx(0.8)

    def test_parse_failure_returns_neutral(self):
        """When no digit found, return neutral 0.6."""
        from graphrag_compare.eval.judge import _PARSE_FAILURE_SCORE
        score, reason = _parse_score_and_reason("This is completely unparseable text.")
        assert score == _PARSE_FAILURE_SCORE
        assert reason == "parse_error"

    def test_markdown_wrapped_score(self):
        """Handle bold markdown: **SCORE: 4** ."""
        score, _ = _parse_score_and_reason("**SCORE: 4**\nREASON: good")
        assert score == pytest.approx(0.8)


# ── LLMJudge integration tests ─────────────────────────────────────────────────

class TestLLMJudge:
    def test_score_returns_judge_score_instance(self):
        judge = _judge_with_responses(
            "SCORE: 4\nREASON: Grounded.",
            "SCORE: 5\nREASON: Directly answers.",
        )
        result = judge.score(_question(), _query_result())
        assert isinstance(result, JudgeScore)

    def test_faithfulness_normalized(self):
        judge = _judge_with_responses(
            "SCORE: 4\nREASON: F.",
            "SCORE: 3\nREASON: R.",
        )
        result = judge.score(_question(), _query_result())
        assert 0.0 <= result.faithfulness <= 1.0

    def test_relevance_normalized(self):
        judge = _judge_with_responses(
            "SCORE: 3\nREASON: F.",
            "SCORE: 5\nREASON: R.",
        )
        result = judge.score(_question(), _query_result())
        assert 0.0 <= result.relevance <= 1.0

    def test_high_scores_on_perfect_answer(self):
        judge = _judge_with_responses(
            "SCORE: 5\nREASON: Fully grounded.",
            "SCORE: 5\nREASON: Directly answers question.",
        )
        result = judge.score(_question(), _query_result())
        assert result.faithfulness == pytest.approx(1.0)
        assert result.relevance == pytest.approx(1.0)

    def test_low_scores_on_hallucinated_answer(self):
        judge = _judge_with_responses(
            "SCORE: 1\nREASON: Completely made up.",
            "SCORE: 1\nREASON: Off topic.",
        )
        result = judge.score(_question(), _query_result(answer="The moon is made of cheese."))
        assert result.faithfulness == pytest.approx(0.2)
        assert result.relevance == pytest.approx(0.2)

    def test_reasoning_is_combined(self):
        judge = _judge_with_responses(
            "SCORE: 4\nREASON: Well supported by context.",
            "SCORE: 4\nREASON: Addresses the question well.",
        )
        result = judge.score(_question(), _query_result())
        # Both reasons should appear in combined reasoning
        assert "context" in result.reasoning.lower() or "question" in result.reasoning.lower()

    def test_no_context_chunks_still_works(self):
        """When context_chunks is empty, the faithfulness prompt still runs."""
        judge = _judge_with_responses(
            "SCORE: 3\nREASON: No context provided.",
            "SCORE: 4\nREASON: Partially relevant.",
        )
        result = judge.score(_question(), _query_result(chunks=[]))
        assert isinstance(result, JudgeScore)

    def test_llm_called_twice(self):
        """Judge makes exactly 2 LLM calls (faithfulness + relevance)."""
        llm = FakeLLM(responses=[
            "SCORE: 4\nREASON: F.",
            "SCORE: 4\nREASON: R.",
        ])
        judge = LLMJudge(llm=llm)
        judge.score(_question(), _query_result())
        # FakeLLM uses _idx to track position — after 2 calls it should be at 2
        assert llm._idx == 2
