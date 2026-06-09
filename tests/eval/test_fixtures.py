"""Tests for the golden question fixtures.

These are structural/contract tests — they verify that every question in the
golden set has the right shape, not that the answers are correct.
"""
import pytest

from graphrag_compare.eval.fixtures import (
    GOLDEN_QUESTIONS,
    get_by_category,
    get_by_mode,
)
from graphrag_compare.eval.models import Category


class TestGoldenQuestionCount:
    def test_total_count(self):
        # 6 categories × 5 questions each = 30
        assert len(GOLDEN_QUESTIONS) == 30

    def test_five_per_category(self):
        """Each category must have exactly 5 questions."""
        for cat in Category:
            questions = get_by_category(cat)
            assert len(questions) == 5, (
                f"Category {cat.value} has {len(questions)} questions, expected 5"
            )


class TestGoldenQuestionFields:
    @pytest.mark.parametrize("q", GOLDEN_QUESTIONS, ids=[q.question_id for q in GOLDEN_QUESTIONS])
    def test_question_id_non_empty(self, q):
        assert q.question_id.strip() != ""

    @pytest.mark.parametrize("q", GOLDEN_QUESTIONS, ids=[q.question_id for q in GOLDEN_QUESTIONS])
    def test_question_text_non_empty(self, q):
        assert q.question.strip() != ""

    @pytest.mark.parametrize("q", GOLDEN_QUESTIONS, ids=[q.question_id for q in GOLDEN_QUESTIONS])
    def test_valid_category(self, q):
        assert q.category in Category

    @pytest.mark.parametrize("q", GOLDEN_QUESTIONS, ids=[q.question_id for q in GOLDEN_QUESTIONS])
    def test_valid_expected_mode(self, q):
        assert q.expected_mode in ("local", "global"), (
            f"{q.question_id}: expected_mode must be 'local' or 'global', got {q.expected_mode!r}"
        )

    @pytest.mark.parametrize("q", GOLDEN_QUESTIONS, ids=[q.question_id for q in GOLDEN_QUESTIONS])
    def test_ground_truth_non_empty(self, q):
        assert q.ground_truth.strip() != ""

    @pytest.mark.parametrize("q", GOLDEN_QUESTIONS, ids=[q.question_id for q in GOLDEN_QUESTIONS])
    def test_ground_truth_entities_is_list(self, q):
        assert isinstance(q.ground_truth_entities, list)


class TestGoldenQuestionIds:
    def test_ids_are_unique(self):
        ids = [q.question_id for q in GOLDEN_QUESTIONS]
        assert len(ids) == len(set(ids)), "Duplicate question_ids found"

    def test_id_format(self):
        """IDs must follow the format <letter><two-digit-number> e.g. A01, B05."""
        import re
        pattern = re.compile(r"^[A-F]\d{2}$")
        for q in GOLDEN_QUESTIONS:
            assert pattern.match(q.question_id), (
                f"question_id {q.question_id!r} does not match expected pattern"
            )


class TestCategoryDistribution:
    def test_global_questions_are_c_and_f(self):
        """C and F categories should always route global."""
        for q in GOLDEN_QUESTIONS:
            if q.category in (Category.C, Category.F):
                assert q.expected_mode == "global", (
                    f"{q.question_id}: Cat {q.category.value} should be global"
                )

    def test_d_questions_have_empty_entities(self):
        """Negative questions should not have required entities (abstain test)."""
        for q in get_by_category(Category.D):
            assert q.ground_truth_entities == [], (
                f"{q.question_id}: negative question should have no expected entities"
            )


class TestHelperFunctions:
    def test_get_by_category_returns_correct_subset(self):
        a_questions = get_by_category(Category.A)
        for q in a_questions:
            assert q.category == Category.A

    def test_get_by_mode_local(self):
        local_qs = get_by_mode("local")
        assert len(local_qs) > 0
        for q in local_qs:
            assert q.expected_mode == "local"

    def test_get_by_mode_global(self):
        global_qs = get_by_mode("global")
        assert len(global_qs) > 0
        for q in global_qs:
            assert q.expected_mode == "global"

    def test_get_by_mode_covers_all(self):
        """local + global should equal total."""
        local_qs = get_by_mode("local")
        global_qs = get_by_mode("global")
        assert len(local_qs) + len(global_qs) == len(GOLDEN_QUESTIONS)
