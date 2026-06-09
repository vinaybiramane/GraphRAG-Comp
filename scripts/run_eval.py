#!/usr/bin/env python
"""Evaluation CLI — runs golden questions through all retrieval pipelines and prints the scorecard.

Usage:
    # Dry run (uses FakeLLM, no real LLM calls, 3 questions)
    python scripts/run_eval.py --dry-run --limit 3

    # Full run against all 25 golden questions
    python scripts/run_eval.py

    # Full run with custom run_id for trend tracking
    python scripts/run_eval.py --run-id 2026-06-09-baseline

    # Run only specific pipelines
    python scripts/run_eval.py --pipelines traditional_rag graphrag_local

    # Use dynamic questions from live graph instead of golden fixtures
    python scripts/run_eval.py --dynamic

    # Reload and re-render scorecard from a previous run (no new LLM calls)
    python scripts/run_eval.py --load-run <run_id>

What this script does
─────────────────────
1. Build Container (adapters wired from .env / environment variables)
2. Load golden questions (or dynamic if --dynamic)
3. Build retrieval pipelines
4. For each (question, pipeline): call pipeline.query(), call LLM judge, persist result
5. Build and print scorecard
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from graphrag_compare.config import Settings
from graphrag_compare.container import Container

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)


# ── Argument parsing ───────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run evaluation and print scorecard",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Use FakeLLM for judge and pipelines — no real API calls.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N questions (useful for quick smoke tests).",
    )
    p.add_argument(
        "--run-id",
        default=None,
        help="Human-readable run identifier for the scorecard (default: auto UUID).",
    )
    p.add_argument(
        "--pipelines",
        nargs="+",
        choices=["traditional_rag", "graphrag_local", "graphrag_global"],
        default=["traditional_rag", "graphrag_local", "graphrag_global"],
        help="Which pipelines to include (default: all three).",
    )
    p.add_argument(
        "--dynamic",
        action="store_true",
        help="Generate questions dynamically from the live graph instead of golden fixtures.",
    )
    p.add_argument(
        "--load-run",
        default=None,
        metavar="RUN_ID",
        help="Skip evaluation — load an existing run from SQLite and re-render its scorecard.",
    )
    p.add_argument(
        "--output",
        default=None,
        metavar="FILE",
        help="Write scorecard to a text file in addition to stdout.",
    )
    return p.parse_args()


# ── Pipeline construction ──────────────────────────────────────────────────────

def build_pipelines(args, container: Container) -> dict:
    """Build RetrievalPipeline instances keyed by name.

    In dry-run mode, all pipelines use FakeLLM and FakeEmbedder.
    In production mode, they use the adapters wired by Container.
    """
    from graphrag_compare.adapters.llm.fake import FakeLLM
    from graphrag_compare.adapters.embeddings.fake import FakeEmbedder
    from graphrag_compare.adapters.persistence.milvus.vectors import MilvusVectorRepository
    from graphrag_compare.adapters.persistence.neo4j.connection import connect as neo4j_connect
    from graphrag_compare.adapters.persistence.neo4j.graph import Neo4jGraphRepository
    from graphrag_compare.retrieval.traditional import TraditionalRAGPipeline
    from graphrag_compare.retrieval.graphrag_local import GraphRAGLocalSearch
    from graphrag_compare.retrieval.graphrag_global import GraphRAGGlobalSearch

    settings = container.settings

    if args.dry_run:
        llm = FakeLLM()
        embedder = FakeEmbedder(dimension=settings.embedding_dim)
        # Use fake repos that return empty results
        from unittest.mock import MagicMock
        chunk_repo = MagicMock()
        chunk_repo.search_bm25.return_value = []
        chunk_repo.get_by_ids.return_value = []
        vector_repo = MagicMock()
        vector_repo.search.return_value = []
        graph_repo = MagicMock()
        graph_repo.search_entities_by_name.return_value = []
        graph_repo.get_neighbors.return_value = []
        graph_repo.get_entity_relationships.return_value = []
        graph_repo.get_community_summaries.return_value = [
            "Community: MCU films cluster with shared Avengers characters.",
            "Community: Christopher Nolan films form a tight auteur cluster.",
        ]
    else:
        llm = container.llm
        embedder = container.embedder
        chunk_repo = container.chunks
        vector_repo = _build_vector_repo(settings)
        graph_repo = _build_graph_repo(settings)

    pipelines: dict = {}

    if "traditional_rag" in args.pipelines:
        pipelines["traditional_rag"] = TraditionalRAGPipeline(
            chunk_repo=chunk_repo,
            vector_repo=vector_repo,
            embedder=embedder,
            llm=llm,
        )

    if "graphrag_local" in args.pipelines:
        pipelines["graphrag_local"] = GraphRAGLocalSearch(
            graph_repo=graph_repo,
            chunk_repo=chunk_repo,
            vector_repo=vector_repo,
            embedder=embedder,
            llm=llm,
        )

    if "graphrag_global" in args.pipelines:
        pipelines["graphrag_global"] = GraphRAGGlobalSearch(
            graph_repo=graph_repo,
            llm=llm,
        )

    return pipelines


def _build_vector_repo(settings):
    try:
        from graphrag_compare.adapters.persistence.milvus.vectors import MilvusVectorRepository
        return MilvusVectorRepository(
            host=settings.milvus_host,
            port=settings.milvus_port,
            collection_name=settings.milvus_collection,
            dimension=settings.embedding_dim,
        )
    except Exception as exc:
        logger.warning("Milvus unavailable (%s) — using fake vector repo", exc)
        from unittest.mock import MagicMock
        repo = MagicMock()
        repo.search.return_value = []
        return repo


def _build_graph_repo(settings):
    try:
        from graphrag_compare.adapters.persistence.neo4j.connection import connect as neo4j_connect
        from graphrag_compare.adapters.persistence.neo4j.graph import Neo4jGraphRepository
        driver = neo4j_connect(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
        return Neo4jGraphRepository(driver)
    except Exception as exc:
        logger.warning("Neo4j unavailable (%s) — using fake graph repo", exc)
        from unittest.mock import MagicMock
        repo = MagicMock()
        repo.search_entities_by_name.return_value = []
        repo.get_neighbors.return_value = []
        repo.get_entity_relationships.return_value = []
        repo.get_community_summaries.return_value = []
        return repo


# ── Question loading ───────────────────────────────────────────────────────────

def load_questions(args, container: Container) -> list:
    from graphrag_compare.eval.fixtures import GOLDEN_QUESTIONS

    if args.dynamic:
        try:
            graph_repo = _build_graph_repo(container.settings)
            from graphrag_compare.eval.generator import DynamicQuestionGenerator
            gen = DynamicQuestionGenerator(graph_repo=graph_repo)
            questions = gen.generate()
            logger.info("Loaded %d dynamic questions from graph", len(questions))
        except Exception as exc:
            logger.warning("Dynamic generator failed (%s) — falling back to golden", exc)
            questions = GOLDEN_QUESTIONS
    else:
        questions = GOLDEN_QUESTIONS
        logger.info("Loaded %d golden questions", len(questions))

    if args.limit:
        questions = questions[:args.limit]
        logger.info("Limited to %d questions (--limit %d)", len(questions), args.limit)

    return questions


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    settings = Settings()
    container = Container(settings)

    # ── Load run mode (no new evaluation) ─────────────────────────────────────
    if args.load_run:
        from graphrag_compare.adapters.persistence.sqlite.eval import SQLiteEvalRepository
        from graphrag_compare.eval.scorecard import build_scorecard, render_scorecard
        eval_repo = SQLiteEvalRepository(container._conn)
        results = eval_repo.get_by_run(args.load_run)
        if not results:
            print(f"No results found for run_id: {args.load_run}")
            sys.exit(1)
        scorecard = build_scorecard(results, run_id=args.load_run)
        rendered = render_scorecard(scorecard)
        print(rendered)
        if args.output:
            Path(args.output).write_text(rendered, encoding="utf-8")
            print(f"\nScorecard written to: {args.output}")
        return

    # ── Normal evaluation mode ─────────────────────────────────────────────────
    from graphrag_compare.adapters.persistence.sqlite.eval import SQLiteEvalRepository
    from graphrag_compare.eval.judge import LLMJudge
    from graphrag_compare.eval.runner import EvaluationRunner
    from graphrag_compare.eval.scorecard import build_scorecard, render_scorecard

    if args.dry_run:
        logger.info("DRY-RUN MODE — using FakeLLM, no real API calls")
        from graphrag_compare.adapters.llm.fake import FakeLLM
        judge_llm = FakeLLM(responses=[
            # Alternate faithfulness + relevance for each question/pipeline combo
            "SCORE: 4\nREASON: Dry-run evaluation — context grounded.",
            "SCORE: 3\nREASON: Dry-run evaluation — partially relevant.",
        ] * 500)
    else:
        judge_llm = container.llm

    judge = LLMJudge(llm=judge_llm)
    eval_repo = SQLiteEvalRepository(container._conn)
    runner = EvaluationRunner(judge=judge, eval_repo=eval_repo)

    questions = load_questions(args, container)
    pipelines = build_pipelines(args, container)

    logger.info(
        "Starting evaluation: %d questions × %d pipelines",
        len(questions), len(pipelines),
    )

    results, summary = runner.run(
        questions=questions,
        pipelines=pipelines,
        run_id=args.run_id,
    )

    print(f"\nRun complete: {summary.succeeded} succeeded, {summary.failed} failed")

    if not results:
        print("No results to display.")
        return

    scorecard = build_scorecard(results, run_id=summary.run_id)
    rendered = render_scorecard(scorecard)
    print("\n" + rendered)

    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
        print(f"\nScorecard written to: {args.output}")

    print(f"\nResults persisted to SQLite. Run ID: {summary.run_id}")
    print(f"Re-render with: python scripts/run_eval.py --load-run {summary.run_id}")


if __name__ == "__main__":
    main()
