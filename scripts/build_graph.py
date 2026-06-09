#!/usr/bin/env python
"""CLI to run the graph construction phase (community detection + summarisation).

Run this AFTER scripts/ingest.py has populated Neo4j with entities/relationships.

Usage:
    python scripts/build_graph.py                       # full build
    python scripts/build_graph.py --dry-run             # detect communities, skip LLM summaries
    python scripts/build_graph.py --min-size 5          # skip communities smaller than 5
    python scripts/build_graph.py --top-k 20            # summarise only top 20 communities

Why separate from ingest.py?
    Ingestion is per-document and resumable.
    Community detection is global — it needs the full entity graph.
    Running them separately lets you re-detect communities after adding more
    movies without re-ingesting the ones already done.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from graphrag_compare.config import Settings
from graphrag_compare.container import Container
from graphrag_compare.graph.builder import GraphBuilder, GraphBuilderConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build community graph from ingested entities"
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Detect communities but skip LLM summarisation (fast, no API cost)",
    )
    p.add_argument(
        "--min-size",
        type=int,
        default=3,
        help="Minimum community size to summarise (default: 3)",
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Summarise only the top-k largest communities (default: 50)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings()
    container = Container(settings)

    # Wire Neo4j
    try:
        from graphrag_compare.adapters.persistence.neo4j.connection import (
            connect as neo4j_connect,
            ensure_indexes,
        )
        from graphrag_compare.adapters.persistence.neo4j.graph import Neo4jGraphRepository

        driver = neo4j_connect(
            settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
        )
        ensure_indexes(driver)
        graph_repo = Neo4jGraphRepository(driver=driver)
        logger.info("Neo4j connected")
    except Exception as exc:
        logger.error("Cannot connect to Neo4j: %s", exc)
        logger.error("Is docker compose up? Run: docker compose up -d")
        sys.exit(1)

    # In dry-run mode swap the real LLM for the fake one so no API calls are made.
    # The FakeLLM returns deterministic responses — communities will be upserted
    # with placeholder summaries, which is fine for structural inspection.
    if args.dry_run:
        from graphrag_compare.adapters.llm.fake import FakeLLM
        llm = FakeLLM()
        logger.info("Dry-run mode: using FakeLLM (no API calls)")
    else:
        llm = container.llm

    config = GraphBuilderConfig(
        min_community_size=args.min_size,
        summarize_top_k=0 if args.dry_run else args.top_k,
    )

    builder = GraphBuilder(graph_repo=graph_repo, llm=llm, config=config)

    logger.info("Starting graph build (min_size=%d, top_k=%d, dry_run=%s)",
                args.min_size, args.top_k, args.dry_run)

    stats = builder.build()

    # ── Print summary report ──────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("  Graph Build Complete")
    print("=" * 50)
    print(f"  Entities        : {stats.entity_count:,}")
    if stats.type_distribution:
        for etype, count in sorted(stats.type_distribution.items(), key=lambda x: -x[1]):
            print(f"    {etype:<15}: {count:,}")
    print(f"  Relationships   : {stats.relationship_count:,}")
    print(f"  Communities     : {stats.community_count:,}")
    print(f"  Summarised      : {stats.summarized_count:,}")
    print(f"  Too small       : {stats.skipped_small_count:,}")
    print("=" * 50)

    container.close()


if __name__ == "__main__":
    main()
