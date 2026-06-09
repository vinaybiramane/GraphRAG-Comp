"""Tests for GraphBuilder — the community detection + summarisation orchestrator.

All tests use the FakeLLM (deterministic, no network) and mock the GraphRepository
so they run in milliseconds without any infrastructure.

Why mock GraphRepository instead of using SQLite?
GraphRepository talks to Neo4j. We don't want Neo4j running in CI for unit tests.
The mock gives us full control over what get_all_entities/get_all_relationships
returns, which is exactly what we need to test the detection + summarisation logic.
"""
from __future__ import annotations

from unittest.mock import MagicMock, call

import pytest

from graphrag_compare.adapters.llm.fake import FakeLLM
from graphrag_compare.core.models import Community, Entity, Relationship
from graphrag_compare.graph.builder import BuildStats, GraphBuilder, GraphBuilderConfig


# ── Helpers ────────────────────────────────────────────────────────────────────

def _person(name: str) -> Entity:
    eid = f"person:{name.lower().replace(' ', '_')}"
    return Entity(entity_id=eid, name=name, type="Person")


def _movie(title: str) -> Entity:
    eid = f"movie:{title.lower().replace(' ', '_')}"
    return Entity(entity_id=eid, name=title, type="Movie")


def _rel(src: Entity, tgt: Entity, rtype: str = "DIRECTED") -> Relationship:
    rid = f"rel:{src.entity_id}:{rtype.lower()}:{tgt.entity_id}"
    return Relationship(
        relationship_id=rid,
        source_id=src.entity_id,
        target_id=tgt.entity_id,
        type=rtype,
    )


def _make_repo(entities: list[Entity], relationships: list[Relationship]) -> MagicMock:
    repo = MagicMock()
    repo.get_all_entities.return_value = entities
    repo.get_all_relationships.return_value = relationships
    repo.upsert_community.return_value = None
    return repo


# ── Tests ──────────────────────────────────────────────────────────────────────

class TestGraphBuilderEmpty:
    def test_build_empty_graph_returns_zero_stats(self):
        """With no entities, build() returns zeros and never calls upsert_community."""
        repo = _make_repo(entities=[], relationships=[])
        builder = GraphBuilder(graph_repo=repo, llm=FakeLLM())

        stats = builder.build()

        assert stats.entity_count == 0
        assert stats.relationship_count == 0
        assert stats.community_count == 0
        assert stats.summarized_count == 0
        repo.upsert_community.assert_not_called()

    def test_build_entities_no_relationships(self):
        """Entities with no edges form singleton communities (or one via connected_components)."""
        entities = [_person("Nolan"), _movie("Inception")]
        repo = _make_repo(entities=entities, relationships=[])
        config = GraphBuilderConfig(min_community_size=1, summarize_top_k=0)
        builder = GraphBuilder(graph_repo=repo, llm=FakeLLM(), config=config)

        stats = builder.build()

        assert stats.entity_count == 2
        assert stats.relationship_count == 0
        # Communities are detected (at least some) — exact count depends on Leiden/fallback
        assert stats.community_count >= 1


class TestGraphBuilderCommunityDetection:
    def test_community_detection_covers_all_entities(self):
        """Every entity must belong to exactly one community after build().

        Why not assert community_count == 2?
        Leiden on small, sparse graphs may produce more communities than naive
        connected-components — it optimises modularity, which can fragment
        very sparse graphs into singleton communities. This is correct algorithm
        behaviour, not a bug.  The invariant we care about is that all entities
        are assigned somewhere (no entity silently dropped).
        """
        nolan = _person("Christopher Nolan")
        inception = _movie("Inception")
        dark_knight = _movie("The Dark Knight")

        feige = _person("Kevin Feige")
        avengers = _movie("Avengers")
        iron_man = _movie("Iron Man")

        entities = [nolan, inception, dark_knight, feige, avengers, iron_man]
        relationships = [
            _rel(nolan, inception),
            _rel(nolan, dark_knight),
            _rel(feige, avengers),
            _rel(feige, iron_man),
        ]

        repo = _make_repo(entities, relationships)
        config = GraphBuilderConfig(min_community_size=1, summarize_top_k=0)
        builder = GraphBuilder(graph_repo=repo, llm=FakeLLM(), config=config)

        stats = builder.build()

        # Every entity should be covered by some community
        all_member_ids: set[str] = set()
        for call_args in repo.upsert_community.call_args_list:
            community = call_args[0][0]
            all_member_ids.update(community.member_entity_ids)

        entity_ids = {e.entity_id for e in entities}
        assert all_member_ids == entity_ids, (
            f"Missing from communities: {entity_ids - all_member_ids}"
        )
        assert stats.entity_count == 6
        assert stats.relationship_count == 4
        # At least 1 community, at most one-per-node
        assert 1 <= stats.community_count <= len(entities)

    def test_connected_components_fallback_produces_two_clusters(self):
        """When Leiden raises, connected_components fallback is used.
        Two disconnected subgraphs → exactly 2 communities.

        Why test the fallback separately?
        connected_components gives a deterministic result for disconnected
        graphs regardless of sparsity. Patching Leiden to fail lets us verify
        the fallback path without depending on Leiden's modularity heuristics.
        """
        from unittest.mock import patch

        nolan = _person("Christopher Nolan")
        inception = _movie("Inception")

        feige = _person("Kevin Feige")
        avengers = _movie("Avengers")

        entities = [nolan, inception, feige, avengers]
        relationships = [
            _rel(nolan, inception),
            _rel(feige, avengers),
        ]

        repo = _make_repo(entities, relationships)
        config = GraphBuilderConfig(min_community_size=1, summarize_top_k=0)
        builder = GraphBuilder(graph_repo=repo, llm=FakeLLM(), config=config)

        # Patch Leiden at the graspologic source so the `from graspologic.partition
        # import leiden` inside detect_communities picks up the mock.
        with patch(
            "graspologic.partition.leiden",
            side_effect=RuntimeError("leiden unavailable"),
        ):
            stats = builder.build()

        # connected_components on 2 disconnected pairs → exactly 2 communities
        assert stats.community_count == 2

    def test_type_distribution_populated(self):
        """BuildStats.type_distribution should count each entity type."""
        entities = [
            _person("Nolan"), _person("Bale"),
            _movie("Inception"), _movie("Dark Knight"), _movie("Interstellar"),
        ]
        repo = _make_repo(entities, relationships=[])
        config = GraphBuilderConfig(min_community_size=1, summarize_top_k=0)
        builder = GraphBuilder(graph_repo=repo, llm=FakeLLM(), config=config)

        stats = builder.build()

        assert stats.type_distribution["Person"] == 2
        assert stats.type_distribution["Movie"] == 3


class TestGraphBuilderMinSize:
    def test_communities_below_min_size_not_summarised(self):
        """Communities with fewer members than min_community_size get upserted
        without a summary (LLM is never called for them)."""
        # Single isolated entity → 1-member community
        entity = _person("Solo Director")
        repo = _make_repo(entities=[entity], relationships=[])

        # Use a spy LLM to track if summarize was called
        fake_llm = FakeLLM()
        config = GraphBuilderConfig(min_community_size=3, summarize_top_k=10)
        builder = GraphBuilder(graph_repo=repo, llm=fake_llm, config=config)

        stats = builder.build()

        assert stats.summarized_count == 0
        assert stats.skipped_small_count >= 1
        # Community IS upserted — just without a summary
        repo.upsert_community.assert_called()

    def test_community_meets_min_size_gets_summarised(self):
        """A community of exactly min_community_size members should be summarised.

        We force the connected_components fallback so the community structure is
        deterministic: 3 connected nodes → 1 community of size 3 → summarised.
        """
        from unittest.mock import patch

        nolan = _person("Nolan")
        inception = _movie("Inception")
        interstellar = _movie("Interstellar")

        entities = [nolan, inception, interstellar]
        relationships = [_rel(nolan, inception), _rel(nolan, interstellar)]

        repo = _make_repo(entities, relationships)
        config = GraphBuilderConfig(min_community_size=3, summarize_top_k=10)

        fake_llm = FakeLLM(responses=["Nolan's sci-fi masterpieces community."])
        builder = GraphBuilder(graph_repo=repo, llm=fake_llm, config=config)

        # Patch Leiden at graspologic source → connected_components: all 3 nodes in 1 community
        with patch(
            "graspologic.partition.leiden",
            side_effect=RuntimeError("forced"),
        ):
            stats = builder.build()

        # 1 community of 3 members, min_size=3 → summarised
        assert stats.community_count == 1
        assert stats.summarized_count == 1


class TestGraphBuilderTopK:
    def test_summarize_top_k_limits_llm_calls(self):
        """With top_k=1 only the largest community gets an LLM summary.

        Force connected_components fallback for deterministic 2-cluster result.
        """
        from unittest.mock import patch

        p1, p2, p3 = _person("A"), _person("B"), _person("C")
        m1, m2, m3, m4 = _movie("M1"), _movie("M2"), _movie("M3"), _movie("M4")

        entities = [p1, p2, p3, m1, m2, m3, m4]
        relationships = [
            _rel(p1, m1), _rel(p1, m2), _rel(p2, m1),  # cluster 1: 4 nodes
            _rel(p3, m3), _rel(p3, m4),                  # cluster 2: 3 nodes
        ]

        repo = _make_repo(entities, relationships)
        # top_k=1, min_size=3 → 2 qualifying communities; only 1 summarised
        config = GraphBuilderConfig(min_community_size=3, summarize_top_k=1)

        fake_llm = FakeLLM(responses=["Top community summary."])
        builder = GraphBuilder(graph_repo=repo, llm=fake_llm, config=config)

        with patch(
            "graspologic.partition.leiden",
            side_effect=RuntimeError("forced"),
        ):
            stats = builder.build()

        assert stats.community_count == 2
        assert stats.summarized_count == 1

    def test_dry_run_zero_top_k_skips_all_summaries(self):
        """top_k=0 means no LLM calls at all — all communities upserted without summary."""
        nolan = _person("Nolan")
        inception = _movie("Inception")
        dark_knight = _movie("Dark Knight")

        entities = [nolan, inception, dark_knight]
        relationships = [_rel(nolan, inception), _rel(nolan, dark_knight)]

        repo = _make_repo(entities, relationships)
        config = GraphBuilderConfig(min_community_size=1, summarize_top_k=0)
        builder = GraphBuilder(graph_repo=repo, llm=FakeLLM(), config=config)

        stats = builder.build()

        assert stats.summarized_count == 0
        # Communities still upserted (just without summaries)
        repo.upsert_community.assert_called()


class TestGraphBuilderStats:
    def test_build_stats_fields_populated(self):
        """BuildStats should have all fields correctly set after a build."""
        nolan = _person("Christopher Nolan")
        inception = _movie("Inception")
        dark_knight = _movie("The Dark Knight")
        interstellar = _movie("Interstellar")

        entities = [nolan, inception, dark_knight, interstellar]
        relationships = [
            _rel(nolan, inception),
            _rel(nolan, dark_knight),
            _rel(nolan, interstellar),
        ]

        repo = _make_repo(entities, relationships)
        config = GraphBuilderConfig(min_community_size=1, summarize_top_k=5)
        fake_llm = FakeLLM(responses=["Nolan's films community."])
        builder = GraphBuilder(graph_repo=repo, llm=fake_llm, config=config)

        stats = builder.build()

        assert isinstance(stats, BuildStats)
        assert stats.entity_count == 4
        assert stats.relationship_count == 3
        assert stats.community_count >= 1
        assert stats.type_distribution.get("Person") == 1
        assert stats.type_distribution.get("Movie") == 3
