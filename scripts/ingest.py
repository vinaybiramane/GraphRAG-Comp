#!/usr/bin/env python
"""CLI entry point for the ingestion pipeline.

Usage:
    python scripts/ingest.py                  # ingest full corpus
    python scripts/ingest.py --limit 5        # ingest first 5 movies (dev)
    python scripts/ingest.py --franchise MCU  # ingest one franchise only

Requires:
    - .env with GRC_TMDB_API_KEY, GRC_ANTHROPIC_API_KEY (if using real LLM)
    - docker compose up -d (Neo4j + Milvus running)
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from graphrag_compare.config import Settings
from graphrag_compare.container import Container
from graphrag_compare.core.models import Document
from graphrag_compare.ingestion.corpus import build_corpus
from graphrag_compare.ingestion.pipeline import IngestionPipeline, PipelineConfig
from graphrag_compare.ingestion.wikipedia import WikipediaFetcher, build_doc_id

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ingest movie corpus for GraphRAG comparison")
    p.add_argument("--limit", type=int, default=None, help="Limit number of movies (for dev)")
    p.add_argument("--franchise", type=str, default=None, help="Only ingest this franchise")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings()
    container = Container(settings)

    # Wire Milvus (requires docker compose up)
    try:
        from graphrag_compare.adapters.persistence.milvus.collection import get_or_create_collection
        from graphrag_compare.adapters.persistence.milvus.vectors import MilvusVectorRepository
        collection = get_or_create_collection(
            host=settings.milvus_host,
            port=settings.milvus_port,
            dim=container.embedder.dimension,
        )
        vector_repo = MilvusVectorRepository(collection=collection)
        logger.info("Milvus connected")
    except Exception as e:
        logger.warning("Milvus unavailable (%s) — skipping vector storage", e)
        from unittest.mock import MagicMock
        vector_repo = MagicMock()

    # Wire Neo4j (requires docker compose up)
    try:
        from graphrag_compare.adapters.persistence.neo4j.connection import connect as neo4j_connect
        from graphrag_compare.adapters.persistence.neo4j.graph import Neo4jGraphRepository
        driver = neo4j_connect(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
        graph_repo = Neo4jGraphRepository(driver=driver)
        logger.info("Neo4j connected")
    except Exception as e:
        logger.warning("Neo4j unavailable (%s) — skipping graph storage", e)
        from unittest.mock import MagicMock
        graph_repo = MagicMock()

    pipeline = IngestionPipeline(
        doc_repo=container.documents,
        chunk_repo=container.chunks,
        state_repo=container.ingestion_state,
        vector_repo=vector_repo,
        graph_repo=graph_repo,
        llm=container.llm,
        embedder=container.embedder,
        config=PipelineConfig(chunk_max_chars=1000, embedding_batch_size=32),
    )

    corpus = build_corpus()
    if args.franchise:
        corpus = [e for e in corpus if e.franchise == args.franchise]
    if args.limit:
        corpus = corpus[:args.limit]

    fetcher = WikipediaFetcher(
        language=settings.wikipedia_language,
        user_agent=settings.wikipedia_user_agent,
    )

    logger.info("Starting ingestion of %d movies", len(corpus))
    succeeded = failed = skipped = 0

    for entry in corpus:
        doc_id = build_doc_id(entry.tmdb_id, entry.title)

        if (container.ingestion_state.is_done(doc_id, "chunk") and
                container.ingestion_state.is_done(doc_id, "embed") and
                container.ingestion_state.is_done(doc_id, "extract")):
            logger.info("Skipping %s (already complete)", entry.title)
            skipped += 1
            continue

        logger.info("Fetching Wikipedia: %s", entry.title)
        article = fetcher.fetch_with_fallbacks(
            entry.title,
            fallbacks=[f"{entry.title} film", f"{entry.title} ({entry.franchise})"],
        )

        if article is None:
            logger.warning("No Wikipedia article found for: %s", entry.title)
            failed += 1
            continue

        doc = Document(
            doc_id=doc_id,
            title=entry.title,
            source="wikipedia",
            source_ref=article.url,
            raw_text=article.full_text,
            metadata={
                "franchise": entry.franchise,
                "tmdb_id": entry.tmdb_id,
                "sections": article.sections,
            },
        )

        try:
            pipeline.ingest_document(doc)
            succeeded += 1
            logger.info("✓ %s (%s)", entry.title, entry.franchise)
        except Exception as e:
            logger.error("✗ %s — %s", entry.title, e)
            failed += 1

    logger.info("Done: %d succeeded, %d failed, %d skipped", succeeded, failed, skipped)
    container.close()


if __name__ == "__main__":
    main()
