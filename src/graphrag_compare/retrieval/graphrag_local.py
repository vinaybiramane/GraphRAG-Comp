from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from graphrag_compare.core.models import Entity, Provenance, QueryResult, Relationship
from graphrag_compare.core.ports.embeddings import EmbeddingProvider
from graphrag_compare.core.ports.llm import LLMMessage, LLMProvider
from graphrag_compare.core.ports.repositories import (
    ChunkRepository,
    GraphRepository,
    VectorRepository,
)

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a movie knowledge assistant with access to a knowledge graph.
You will be given:
1. A list of entities (people, movies, studios, characters, awards)
2. A list of relationships between those entities
3. Supporting text excerpts from Wikipedia articles

Answer the question using the entities, relationships, AND text excerpts.
The relationships show connections that span multiple documents — use them for
multi-hop reasoning.
If you cannot answer from the provided information, say so clearly.
Be concise and cite specific entities and relationships in your answer."""

_USER_TEMPLATE = """Entities:
{entities}

Relationships:
{relationships}

Source text excerpts:
{context}

Question: {question}

Answer:"""


@dataclass
class LocalSearchConfig:
    """Tuning parameters for GraphRAG local search.

    entity_top_k:
        Max entry-point entities resolved from the question.
        3 is enough for most multi-hop questions — more entities means
        more graph traversal and larger context windows.

    traversal_hops:
        How many hops to walk from each entry entity.
        1 hop = direct neighbours only (fast, focused).
        2 hops = neighbours of neighbours (needed for "A connects to B via C").
        Default 2 to capture genuine multi-hop paths.

    evidence_top_k:
        Max chunk_ids collected from relationship evidence_chunk_ids.
        Capped to prevent context explosion on well-connected entities.

    vector_fallback_k:
        If entity resolution finds nothing (unknown entity names in question),
        fall back to vector search to get at least some relevant chunks.
    """
    entity_top_k: int = 3
    traversal_hops: int = 2
    evidence_top_k: int = 12
    vector_fallback_k: int = 8


class GraphRAGLocalSearch:
    """GraphRAG local search — entity-centric multi-hop retrieval.

    The core difference from traditional RAG:

    Traditional RAG asks: "Which text chunks are semantically similar to the query?"
    GraphRAG local asks: "Which entities relate to this query, and what graph paths
                          connect them? Then retrieve text from those paths."

    This means for a question like "Which actors worked with both Nolan and Spielberg?",
    Traditional RAG retrieves chunks that mention Nolan OR Spielberg separately.
    GraphRAG local finds both as entry entities, traverses their co-actor edges,
    finds the intersection, and assembles context from those specific paths.

    The LLM then gets both the graph structure (entities + relationships) AND
    the supporting text — enabling multi-hop reasoning that's grounded in evidence.
    """

    PIPELINE_NAME = "graphrag_local"

    def __init__(
        self,
        graph_repo: GraphRepository,
        chunk_repo: ChunkRepository,
        vector_repo: VectorRepository,
        embedder: EmbeddingProvider,
        llm: LLMProvider,
        config: LocalSearchConfig | None = None,
    ) -> None:
        self._graph_repo = graph_repo
        self._chunk_repo = chunk_repo
        self._vector_repo = vector_repo
        self._embedder = embedder
        self._llm = llm
        self._config = config or LocalSearchConfig()

    def query(self, question: str) -> QueryResult:
        t_start = time.perf_counter()

        # ── 1. Entity resolution ──────────────────────────────────────────────
        # Try text matching first (fast, accurate for proper nouns).
        # Fall back to vector search if text matching finds nothing.
        entry_entities = self._graph_repo.search_entities_by_name(
            question, top_k=self._config.entity_top_k
        )
        logger.debug("Local search: found %d entry entities for %r", len(entry_entities), question)

        # ── 2. Graph traversal ────────────────────────────────────────────────
        # Walk outward from each entry entity, collecting all neighbours.
        # Using a dict to deduplicate by entity_id while preserving first-seen order.
        all_entities: dict[str, Entity] = {e.entity_id: e for e in entry_entities}

        for entity in entry_entities:
            neighbours = self._graph_repo.get_neighbors(
                entity.entity_id, hops=self._config.traversal_hops
            )
            for n in neighbours:
                if n.entity_id not in all_entities:
                    all_entities[n.entity_id] = n

        logger.debug("Local search: traversal found %d total entities", len(all_entities))

        # ── 3. Collect relationship evidence ─────────────────────────────────
        # For each entity in our subgraph, get all its relationships.
        # Relationships carry evidence_chunk_ids — the chunks where this
        # relationship was extracted. These are the most relevant chunks for
        # answering relational questions.
        all_relationships: dict[str, Relationship] = {}
        evidence_chunk_ids: list[str] = []

        for entity_id in list(all_entities.keys()):
            rels = self._graph_repo.get_entity_relationships(entity_id)
            for rel in rels:
                if rel.relationship_id not in all_relationships:
                    all_relationships[rel.relationship_id] = rel
                    evidence_chunk_ids.extend(rel.evidence_chunk_ids)

        # Deduplicate chunk_ids, preserve order (first occurrence = most referenced)
        seen: set[str] = set()
        deduped_chunk_ids: list[str] = []
        for cid in evidence_chunk_ids:
            if cid not in seen:
                seen.add(cid)
                deduped_chunk_ids.append(cid)
        top_evidence_ids = deduped_chunk_ids[: self._config.evidence_top_k]

        # ── 4. Vector fallback ────────────────────────────────────────────────
        # If graph traversal found no evidence chunks (entity resolution failed
        # or entities have no relationships), fall back to vector search.
        # This ensures the pipeline always returns something useful.
        vector_chunk_ids: list[str] = []
        if not top_evidence_ids:
            logger.info("Local search: no graph evidence — falling back to vector search")
            query_vector = self._embedder.embed([question])[0]
            vector_results = self._vector_repo.search(
                query_vector, top_k=self._config.vector_fallback_k
            )
            vector_chunk_ids = [r.chunk_id for r in vector_results]

        # Merge evidence chunks + vector fallback, deduplicate
        final_chunk_ids_set: set[str] = set(top_evidence_ids)
        final_chunk_ids = list(top_evidence_ids)
        for cid in vector_chunk_ids:
            if cid not in final_chunk_ids_set:
                final_chunk_ids.append(cid)

        if not final_chunk_ids:
            return QueryResult(
                answer="I don't have enough information to answer that.",
                provenance=Provenance(),
                pipeline=self.PIPELINE_NAME,
                latency_ms=(time.perf_counter() - t_start) * 1000,
            )

        # ── 5. Fetch chunk texts ──────────────────────────────────────────────
        chunks = self._chunk_repo.get_by_ids(final_chunk_ids)
        context_texts = [c.text for c in chunks]

        # ── 6. Build rich prompt with entity + relationship context ───────────
        # This is the key GraphRAG advantage: the LLM sees the graph structure
        # explicitly, not just raw text. It can perform multi-hop reasoning
        # because the relationships spell out the connections directly.
        entity_lines = "\n".join(
            f"- {e.name} ({e.type})"
            for e in list(all_entities.values())[:30]  # cap to 30 entities
        )

        rel_lines = "\n".join(
            f"- {r.source_id} --[{r.type}]--> {r.target_id}"
            for r in list(all_relationships.values())[:40]  # cap to 40 relationships
        )

        context = "\n\n---\n\n".join(
            f"[Chunk {i+1}]: {text}" for i, text in enumerate(context_texts)
        )

        messages = [
            LLMMessage(role="system", content=_SYSTEM_PROMPT),
            LLMMessage(
                role="user",
                content=_USER_TEMPLATE.format(
                    entities=entity_lines or "(none found)",
                    relationships=rel_lines or "(none found)",
                    context=context,
                    question=question,
                ),
            ),
        ]
        response = self._llm.complete(messages, temperature=0.1, max_tokens=512)
        latency_ms = (time.perf_counter() - t_start) * 1000

        return QueryResult(
            answer=response.text.strip(),
            provenance=Provenance(
                entity_ids=list(all_entities.keys()),
                relationship_ids=list(all_relationships.keys()),
                chunk_ids=final_chunk_ids,
            ),
            pipeline=self.PIPELINE_NAME,
            latency_ms=round(latency_ms, 1),
            tokens_used=response.input_tokens + response.output_tokens,
            context_chunks=context_texts,
        )
