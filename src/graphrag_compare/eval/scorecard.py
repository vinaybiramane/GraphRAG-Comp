"""Scorecard generator — aggregates EvalResults into a Scorecard + ASCII table.

Why a separate module?
The runner produces raw EvalResults. The scorecard module is a pure function
over those results — no I/O, no LLM calls, just arithmetic. Keeping it separate
makes it trivially testable and means you can re-generate a scorecard from saved
results without re-running the eval.

Winner determination:
    For each category, the pipeline with the highest combined faithfulness + relevance
    average wins. Ties are declared when the scores differ by ≤ WINNER_MARGIN.
"""
from __future__ import annotations

import statistics
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone

from graphrag_compare.eval.models import (
    Category,
    CategoryMetrics,
    EvalResult,
    Scorecard,
)

# Two pipelines are considered tied if their combined score difference ≤ this
WINNER_MARGIN = 0.03


# ── Public API ────────────────────────────────────────────────────────────────

def build_scorecard(
    results: list[EvalResult],
    run_id: str | None = None,
) -> Scorecard:
    """Aggregate a flat list of EvalResults into a Scorecard.

    Parameters
    ----------
    results:
        All EvalResult objects from an EvaluationRunner.run() call.
    run_id:
        If provided, stamped into the Scorecard. Otherwise inferred from results
        or generated fresh.
    """
    if not results:
        raise ValueError("Cannot build a scorecard from an empty results list")

    _run_id = run_id or (results[0].run_id if results else str(uuid.uuid4()))
    timestamp = datetime.now(timezone.utc).isoformat()

    # ── Per-category metrics ───────────────────────────────────────────────────
    # Group by (category, pipeline)
    groups: dict[tuple[str, str], list[EvalResult]] = defaultdict(list)
    for r in results:
        key = (r.question.category.value, r.query_result.pipeline)
        groups[key].append(r)

    per_category: list[CategoryMetrics] = []
    for (cat_val, pipeline), group in sorted(groups.items()):
        per_category.append(
            CategoryMetrics(
                category=Category(cat_val),
                pipeline=pipeline,
                avg_faithfulness=_avg([r.judge_score.faithfulness for r in group]),
                avg_relevance=_avg([r.judge_score.relevance for r in group]),
                avg_entity_hit_rate=_avg([r.entity_hit_rate for r in group]),
                avg_latency_ms=_avg([r.query_result.latency_ms for r in group]),
                avg_tokens=_avg([float(r.query_result.tokens_used) for r in group]),
                n=len(group),
            )
        )

    # ── Winner per category ────────────────────────────────────────────────────
    winner_per_category = _compute_winners(per_category)

    # ── Overall cross-category averages ───────────────────────────────────────
    all_pipelines = sorted({m.pipeline for m in per_category})

    overall_faithfulness = {
        p: _avg([m.avg_faithfulness for m in per_category if m.pipeline == p])
        for p in all_pipelines
    }
    overall_relevance = {
        p: _avg([m.avg_relevance for m in per_category if m.pipeline == p])
        for p in all_pipelines
    }
    cost_comparison = {
        p: _avg([m.avg_tokens for m in per_category if m.pipeline == p])
        for p in all_pipelines
    }
    latency_comparison = {
        p: _avg([m.avg_latency_ms for m in per_category if m.pipeline == p])
        for p in all_pipelines
    }

    return Scorecard(
        run_id=_run_id,
        timestamp=timestamp,
        per_category=per_category,
        winner_per_category=winner_per_category,
        overall_faithfulness=overall_faithfulness,
        overall_relevance=overall_relevance,
        cost_comparison=cost_comparison,
        latency_comparison=latency_comparison,
    )


def render_scorecard(scorecard: Scorecard) -> str:
    """Render a Scorecard as a human-readable ASCII table.

    Example output:
    ═══════════════════════════════════════════════════════════════════
    EVALUATION SCORECARD   run_id=2026-06-09-baseline
    ═══════════════════════════════════════════════════════════════════
    Cat  Pipeline            Faith  Relev  EntityHR  Lat(ms)  Tokens  N
    ───  ──────────────────  ─────  ─────  ────────  ───────  ──────  ─
    A    traditional_rag     0.82   0.79   0.90      120      450     5
    A    graphrag_local      0.83   0.80   0.92      250      820     5
         Winner: TIE
    ───────────────────────────────────────────────────────────────────
    B    traditional_rag     0.71   0.65   0.60      130      460     5
    B    graphrag_local      0.84   0.82   0.85      270      890     5
         Winner: GRAPHRAG_LOCAL
    ...
    """
    lines: list[str] = []
    W = 69
    BOLD = "=" * W
    THIN = "-" * W

    lines.append(BOLD)
    lines.append(f"EVALUATION SCORECARD   run_id={scorecard.run_id}")
    lines.append(f"Timestamp: {scorecard.timestamp}")
    lines.append(BOLD)
    lines.append(
        f"{'Cat':<4} {'Pipeline':<22} {'Faith':>6} {'Relev':>6} "
        f"{'EHR':>6} {'Lat(ms)':>8} {'Tokens':>7} {'N':>3}"
    )
    lines.append(THIN)

    # Group rows by category
    cats_seen: list[str] = []
    cat_groups: dict[str, list[CategoryMetrics]] = defaultdict(list)
    for m in scorecard.per_category:
        cv = m.category.value
        if cv not in cats_seen:
            cats_seen.append(cv)
        cat_groups[cv].append(m)

    for cat_val in cats_seen:
        group = cat_groups[cat_val]
        for m in group:
            lines.append(
                f"{cat_val:<4} {m.pipeline:<22} "
                f"{m.avg_faithfulness:>6.2f} {m.avg_relevance:>6.2f} "
                f"{m.avg_entity_hit_rate:>6.2f} "
                f"{m.avg_latency_ms:>8.0f} {m.avg_tokens:>7.0f} {m.n:>3}"
            )
        winner = scorecard.winner_per_category.get(cat_val, "?")
        lines.append(f"  >> Winner: {winner}")
        lines.append(THIN)

    # Overall
    lines.append("OVERALL AVERAGES")
    all_pipelines = sorted(scorecard.overall_faithfulness)
    for p in all_pipelines:
        lines.append(
            f"  {p:<22} faith={scorecard.overall_faithfulness[p]:.2f}  "
            f"relev={scorecard.overall_relevance[p]:.2f}  "
            f"tokens={scorecard.cost_comparison[p]:.0f}  "
            f"lat={scorecard.latency_comparison[p]:.0f}ms"
        )
    lines.append(BOLD)

    return "\n".join(lines)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _avg(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def _compute_winners(metrics: list[CategoryMetrics]) -> dict[str, str]:
    """For each category, pick the pipeline with the highest combined score."""
    # combined score = average of faithfulness + relevance
    combined: dict[str, dict[str, float]] = defaultdict(dict)
    for m in metrics:
        score = (m.avg_faithfulness + m.avg_relevance) / 2.0
        combined[m.category.value][m.pipeline] = score

    winners: dict[str, str] = {}
    for cat_val, scores in combined.items():
        if len(scores) < 2:
            # Only one pipeline evaluated — it wins by default
            winners[cat_val] = next(iter(scores)).upper()
            continue
        sorted_pipelines = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_name, best_score = sorted_pipelines[0]
        second_name, second_score = sorted_pipelines[1]
        if abs(best_score - second_score) <= WINNER_MARGIN:
            winners[cat_val] = "TIE"
        else:
            winners[cat_val] = best_name.upper()

    return winners
