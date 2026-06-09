from __future__ import annotations

import logging
from dataclasses import dataclass, field

from graphrag_compare.core.models import Entity
from graphrag_compare.core.ports.llm import LLMProvider
from graphrag_compare.core.ports.repositories import GraphRepository
from graphrag_compare.ingestion.communities import (
    CommunitySummarizer,
    CommunityGraph,
    detect_communities,
)

logger = logging.getLogger(__name__)


@dataclass
class GraphBuilderConfig:
    """Tuning knobs for the graph construction phase.

    min_community_size:
        Communities smaller than this are skipped during summarisation.
        Why 3? Singleton and pair communities (1-2 entities) are almost
        always noise — a lone Award node or two co-starring actors with no
        other connections. They don't represent meaningful clusters and
        generating LLM summaries for them wastes tokens.

    summarize_top_k:
        Only summarise the K largest communities.
        Why cap? Each summary = 1 LLM call. A 200-movie corpus might produce
        50-150 communities; summarising all of them costs ~$0.50 and takes
        several minutes on the Anthropic API. The large communities (MCU,
        Nolan films, Disney animations) are the ones global search actually
        benefits from. Tiny communities rarely surface in top-k retrieval.
    """
    min_community_size: int = 3
    summarize_top_k: int = 50


@dataclass
class BuildStats:
    """What GraphBuilder.build() produced — returned to the caller and logged."""
    entity_count: int = 0
    relationship_count: int = 0
    community_count: int = 0
    summarized_count: int = 0
    skipped_small_count: int = 0
    type_distribution: dict[str, int] = field(default_factory=dict)


class GraphBuilder:
    """Reads the full entity graph from Neo4j, detects communities, stores summaries.

    Why is this separate from IngestionPipeline?
    IngestionPipeline is per-document and resumable — it processes one movie at a
    time and can restart mid-corpus. Community detection is global — Leiden needs
    to see every entity and every relationship before it can partition the graph
    into clusters. Merging the two would mean re-running Leiden after each document,
    which is both wasteful and incorrect (partial graphs produce different partitions
    than the full graph).

    Correct execution order:
        scripts/ingest.py       → runs IngestionPipeline per document
        scripts/build_graph.py  → runs GraphBuilder once over all documents

    build_graph.py is idempotent: re-running replaces Community nodes in Neo4j
    with freshly detected ones without affecting entity/relationship nodes.
    """

    def __init__(
        self,
        graph_repo: GraphRepository,
        llm: LLMProvider,
        config: GraphBuilderConfig | None = None,
    ) -> None:
        self._graph_repo = graph_repo
        self._summarizer = CommunitySummarizer(llm=llm)
        self._config = config or GraphBuilderConfig()

    def build(self) -> BuildStats:
        """Full community detection + summarisation pass over the entity graph."""
        stats = BuildStats()

        # ── 1. Read the full entity graph ─────────────────────────────────────
        logger.info("Reading entities from graph store...")
        entities = self._graph_repo.get_all_entities()
        stats.entity_count = len(entities)

        logger.info("Reading relationships from graph store...")
        relationships = self._graph_repo.get_all_relationships()
        stats.relationship_count = len(relationships)

        logger.info(
            "Graph loaded: %d entities, %d relationships",
            stats.entity_count, stats.relationship_count,
        )

        if not entities:
            logger.warning("No entities found — run ingest.py first")
            return stats

        # Count entities by type for stats / inspection
        for e in entities:
            stats.type_distribution[e.type] = stats.type_distribution.get(e.type, 0) + 1

        # ── 2. Build a lookup map for fast entity resolution ──────────────────
        # We need this when passing Entity objects to CommunitySummarizer.
        # A dict is O(1) vs scanning the list for each community member.
        entity_map: dict[str, Entity] = {e.entity_id: e for e in entities}

        # ── 3. Build the networkx-compatible graph structure ──────────────────
        # CommunityGraph is a lightweight dataclass (nodes + edges) that
        # decouples the graph representation from Neo4j driver objects.
        # Why not pass Neo4j records directly to detect_communities?
        # Because detect_communities uses graspologic/networkx — keeping it
        # independent of Neo4j lets us unit-test it with plain Python lists.
        node_ids = [e.entity_id for e in entities]
        edge_pairs = [(r.source_id, r.target_id) for r in relationships]
        community_graph = CommunityGraph(nodes=node_ids, edges=edge_pairs)

        # ── 4. Detect communities (Leiden algorithm) ──────────────────────────
        logger.info("Running community detection (Leiden)...")
        communities = detect_communities(community_graph)
        stats.community_count = len(communities)
        logger.info("Detected %d communities", stats.community_count)

        # ── 5. Sort by size descending so top_k hits the most useful ones ─────
        communities_sorted = sorted(
            communities, key=lambda c: len(c.member_entity_ids), reverse=True
        )

        # ── 6. Summarise top-k communities that meet the minimum size ─────────
        summarized = 0
        for community in communities_sorted:
            size = len(community.member_entity_ids)

            if size < self._config.min_community_size:
                stats.skipped_small_count += 1
                # Still upsert the community node (without summary) so graph
                # traversal can reference it if needed.
                self._graph_repo.upsert_community(community)
                continue

            if summarized >= self._config.summarize_top_k:
                # Upsert remaining large communities without summary.
                self._graph_repo.upsert_community(community)
                continue

            # Resolve entity objects for richer summary prompts.
            # Some entity_ids in the community might not be in entity_map if
            # they were filtered out by schema enforcement — use the id as
            # fallback so CommunitySummarizer still gets a name list.
            member_entities = [
                entity_map.get(eid, Entity(entity_id=eid, name=eid, type="Unknown"))
                for eid in community.member_entity_ids
            ]

            logger.info(
                "Summarising community %s (%d members)...",
                community.community_id, size,
            )
            summarized_community = self._summarizer.summarize(community, member_entities)
            self._graph_repo.upsert_community(summarized_community)
            summarized += 1

        stats.summarized_count = summarized
        logger.info(
            "Graph build complete: %d communities (%d summarised, %d too small)",
            stats.community_count, stats.summarized_count, stats.skipped_small_count,
        )
        return stats
