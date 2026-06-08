from __future__ import annotations

import logging
from dataclasses import dataclass

from graphrag_compare.core.models import Document
from graphrag_compare.core.ports.embeddings import EmbeddingProvider
from graphrag_compare.core.ports.llm import LLMProvider
from graphrag_compare.core.ports.repositories import (
    ChunkRepository,
    DocumentRepository,
    GraphRepository,
    IngestionStateRepository,
    VectorRepository,
)
from graphrag_compare.ingestion.chunker import chunk_article
from graphrag_compare.ingestion.extractor import EntityRelationExtractor
from graphrag_compare.ingestion.wikipedia import WikipediaArticle

logger = logging.getLogger(__name__)

_STAGE_CHUNK = "chunk"
_STAGE_EMBED = "embed"
_STAGE_EXTRACT = "extract"


@dataclass
class PipelineConfig:
    chunk_max_chars: int = 1000
    embedding_batch_size: int = 32


class IngestionPipeline:
    """Orchestrates all ingestion stages for a single document.

    Stage order: store_raw → chunk → embed → extract
    Each stage is idempotent and gated by IngestionStateRepository.

    Why per-stage state tracking?
    - Embedding 200 movies × 50 chunks takes ~10 minutes locally.
    - Extraction (LLM call per chunk) takes much longer.
    - If the process crashes at chunk 1500 of 10000, re-running resumes
      from chunk 1500, not the beginning.

    Why not a single transaction?
    - Writes go to 3 different systems (SQLite, Milvus, Neo4j).
    - Cross-system transactions don't exist.
    - Idempotent upserts + state tracking = safe at-least-once delivery.
    """

    def __init__(
        self,
        doc_repo: DocumentRepository,
        chunk_repo: ChunkRepository,
        state_repo: IngestionStateRepository,
        vector_repo: VectorRepository,
        graph_repo: GraphRepository,
        llm: LLMProvider,
        embedder: EmbeddingProvider,
        config: PipelineConfig | None = None,
    ) -> None:
        self._doc_repo = doc_repo
        self._chunk_repo = chunk_repo
        self._state_repo = state_repo
        self._vector_repo = vector_repo
        self._graph_repo = graph_repo
        self._extractor = EntityRelationExtractor(llm=llm)
        self._embedder = embedder
        self._config = config or PipelineConfig()

    def ingest_document(self, doc: Document) -> None:
        """Run all ingestion stages for a document, skipping completed ones."""
        doc_id = doc.doc_id

        # Always upsert the raw document (cheap, idempotent)
        self._doc_repo.upsert(doc)

        # Stage: chunk
        if not self._state_repo.is_done(doc_id, _STAGE_CHUNK):
            article = WikipediaArticle(
                title=doc.title,
                url=doc.source_ref,
                summary="",
                full_text=doc.raw_text,
                sections=doc.metadata.get("sections", {}),
            )
            chunks = chunk_article(doc_id, article, max_chars=self._config.chunk_max_chars)
            self._chunk_repo.add_many(chunks)
            self._state_repo.set_state(doc_id, _STAGE_CHUNK, "done")
            logger.info("Chunked %s → %d chunks", doc_id, len(chunks))
        else:
            chunks = self._chunk_repo.get_by_doc(doc_id)

        # Stage: embed
        if not self._state_repo.is_done(doc_id, _STAGE_EMBED):
            texts = [c.text for c in chunks]
            chunk_ids = [c.chunk_id for c in chunks]
            doc_ids_list = [c.doc_id for c in chunks]
            batch = self._config.embedding_batch_size
            for i in range(0, len(texts), batch):
                vecs = self._embedder.embed(texts[i:i + batch])
                self._vector_repo.upsert_chunks(
                    chunk_ids[i:i + batch], vecs, doc_ids_list[i:i + batch]
                )
            self._state_repo.set_state(doc_id, _STAGE_EMBED, "done")
            logger.info("Embedded %d chunks for %s", len(chunks), doc_id)

        # Stage: extract (GraphRAG only)
        if not self._state_repo.is_done(doc_id, _STAGE_EXTRACT):
            for chunk in chunks:
                entities, relationships = self._extractor.extract(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    doc_id=doc_id,
                )
                for entity in entities:
                    self._graph_repo.upsert_entity(entity)
                for rel in relationships:
                    self._graph_repo.upsert_relationship(rel)
            self._state_repo.set_state(doc_id, _STAGE_EXTRACT, "done")
            logger.info("Extracted entities/rels for %s", doc_id)
