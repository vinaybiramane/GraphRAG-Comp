from __future__ import annotations

import logging
from dataclasses import dataclass, field

import networkx as nx

from graphrag_compare.core.models import Community, Entity
from graphrag_compare.core.ports.llm import LLMMessage, LLMProvider

logger = logging.getLogger(__name__)


@dataclass
class CommunityGraph:
    """Lightweight graph for community detection input."""
    nodes: list[str]
    edges: list[tuple[str, str]]


def detect_communities(graph: CommunityGraph) -> list[Community]:
    """Detect communities using Leiden algorithm (via graspologic).

    Why Leiden (not Louvain)?
    - Leiden guarantees communities are well-connected internally.
    - Louvain can produce disconnected communities — a known flaw.
    - Microsoft GraphRAG uses Leiden for this reason.

    Algorithm:
    1. Each node starts as its own community
    2. Nodes with dense connections get merged iteratively
    3. Stops when modularity (cluster quality) stops improving

    Falls back to connected_components if graspologic fails.
    """
    if not graph.nodes:
        return []

    if len(graph.nodes) == 1:
        return [Community(community_id="c0", level=0, member_entity_ids=graph.nodes[:])]

    G = nx.Graph()
    G.add_nodes_from(graph.nodes)
    G.add_edges_from(graph.edges)

    try:
        from graspologic.partition import leiden
        node_list = list(G.nodes())
        adj = nx.to_numpy_array(G, nodelist=node_list)
        labels = leiden(adj, random_seed=42)
        community_map: dict[int, list[str]] = {}
        for node, label in zip(node_list, labels):
            community_map.setdefault(int(label), []).append(node)
    except Exception as e:
        logger.warning("Leiden failed (%s), falling back to connected components", e)
        community_map = {}
        for idx, component in enumerate(nx.connected_components(G)):
            community_map[idx] = list(component)

    return [
        Community(
            community_id=f"c{cid}",
            level=0,
            member_entity_ids=members,
        )
        for cid, members in community_map.items()
    ]


_SUMMARY_SYSTEM = """You are a knowledge graph analyst. Given a list of entities
that form a community (a dense cluster of related nodes), write a concise
2-3 sentence summary describing what this community represents, what connects
the entities, and why they cluster together."""

_SUMMARY_USER = """Community members:
{entity_list}

Write a 2-3 sentence summary of what this community represents."""


class CommunitySummarizer:
    """Generates prose summaries for detected communities using an LLM.

    Why summaries?
    - A community is just a list of entity IDs — not retrievable by text search.
    - The summary converts that list into natural language that the LLM can
      reason over during global search queries.
    - These are the "documents" that GraphRAG's global search retrieves when
      answering thematic questions like "What are the major film communities?"
    """

    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    def summarize(self, community: Community, entities: list[Entity]) -> Community:
        """Return a new Community with the summary field populated."""
        if entities:
            entity_list = "\n".join(f"- {e.name} ({e.type})" for e in entities)
        else:
            entity_list = "\n".join(f"- {eid}" for eid in community.member_entity_ids[:20])

        messages = [
            LLMMessage(role="system", content=_SUMMARY_SYSTEM),
            LLMMessage(role="user", content=_SUMMARY_USER.format(entity_list=entity_list)),
        ]
        response = self._llm.complete(messages, temperature=0.3, max_tokens=256)
        return Community(
            community_id=community.community_id,
            level=community.level,
            member_entity_ids=community.member_entity_ids,
            summary=response.text.strip(),
        )
