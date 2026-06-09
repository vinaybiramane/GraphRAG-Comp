"""Evaluation framework domain models.

These models are the backbone of the scorecard — every metric computation,
database row, and report column maps to a field here.

Design principle: all eval models are plain dataclasses (not Pydantic),
because they are internal to the evaluation pipeline and never serialised
over HTTP. SQLite adapters convert to/from these manually.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from graphrag_compare.core.models import QueryResult


class Category(str, Enum):
    """Six evaluation categories from the design spec §6.

    Each category tests a different retrieval capability.
    The winner_per_category in the Scorecard tells you which pipeline
    excels in each dimension — this is the core 'learning' deliverable.
    """
    A = "A"   # Single-hop factual — "Who directed Inception?"
    B = "B"   # Multi-hop relational — "Who connects Nolan to Spielberg?"
    C = "C"   # Global/thematic — "What are the major creative groups?"
    D = "D"   # Negative — "Who directed [nonexistent film]?"
    E = "E"   # Temporal — "List Nolan's films in order"
    F = "F"   # Comparative — "Compare Scorsese vs Tarantino collaborators"


@dataclass
class EvalQuestion:
    """A single evaluation question with its ground truth and metadata.

    Why ground_truth_entities (list) instead of a single expected answer?
    Free-text answers are hard to compare exactly — "Nolan" and "Christopher Nolan"
    should both be correct. entity_hit_rate counts how many key entities appear
    in the answer, which is a forgiving but meaningful accuracy signal.

    expected_mode guides the router and tells Plan 06 which pipeline should
    be the PRIMARY one evaluated for this question.
    """
    question_id: str
    question: str
    category: Category
    expected_mode: str                          # "local" | "global"
    ground_truth: str                           # human-written expected answer
    ground_truth_entities: list[str] = field(default_factory=list)
    notes: str = ""                             # optional context for reviewers


@dataclass
class JudgeScore:
    """Output of the LLM-as-judge evaluation.

    Why 1-5 internally before normalising to 0-1?
    The LLM naturally produces integer ratings (1, 2, 3, 4, 5).
    Asking for floats introduces noise in the response parsing.
    We normalise after parsing: 0.0, 0.2, 0.4, 0.6, 0.8, 1.0.

    faithfulness: Did the answer stay grounded in context_chunks?
                  Low score = hallucination risk.
    relevance:    Did the answer address the question directly?
                  Low score = off-topic or evasive answer.
    reasoning:    One-sentence judge explanation — shown in the scorecard
                  so humans can spot systematic judge errors.
    """
    faithfulness: float         # 0.0 – 1.0
    relevance: float            # 0.0 – 1.0
    reasoning: str = ""


@dataclass
class EvalResult:
    """A single (question, pipeline) evaluation instance — one row in eval_results."""
    result_id: str
    run_id: str
    timestamp: str
    question: EvalQuestion
    query_result: QueryResult
    judge_score: JudgeScore
    entity_hit_rate: float      # fraction of ground_truth_entities found in answer

    @classmethod
    def create(
        cls,
        run_id: str,
        question: EvalQuestion,
        query_result: QueryResult,
        judge_score: JudgeScore,
        entity_hit_rate: float,
    ) -> "EvalResult":
        return cls(
            result_id=str(uuid.uuid4()),
            run_id=run_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            question=question,
            query_result=query_result,
            judge_score=judge_score,
            entity_hit_rate=entity_hit_rate,
        )


@dataclass
class CategoryMetrics:
    """Aggregate metrics for one (category, pipeline) pair."""
    category: Category
    pipeline: str
    avg_faithfulness: float
    avg_relevance: float
    avg_entity_hit_rate: float
    avg_latency_ms: float
    avg_tokens: float
    n: int                      # number of questions evaluated


@dataclass
class Scorecard:
    """Full evaluation scorecard — the primary deliverable of Plan 05.

    per_category: fine-grained breakdown by question type
    winner_per_category: which pipeline won each category
    overall_*: cross-category averages
    cost_comparison: avg tokens per query per pipeline

    The honest scorecard shows:
    - GraphRAG wins B (multi-hop) and C (global) significantly
    - Traditional RAG ties or wins A (single-hop) on latency
    - GraphRAG uses more tokens (higher cost per query)
    This is the learning outcome — when to use each technique.
    """
    run_id: str
    timestamp: str
    per_category: list[CategoryMetrics]
    winner_per_category: dict[str, str]         # category → "traditional_rag" | "graphrag_*" | "TIE"
    overall_faithfulness: dict[str, float]      # pipeline → avg score
    overall_relevance: dict[str, float]
    cost_comparison: dict[str, float]           # pipeline → avg tokens
    latency_comparison: dict[str, float]        # pipeline → avg ms
