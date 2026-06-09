#!/usr/bin/env python
"""Graph health inspection tool — use this before running evaluation.

Prints node counts, relationship counts, community stats, top communities,
orphan nodes, and a sample graph traversal.

Usage:
    python scripts/inspect_graph.py
    python scripts/inspect_graph.py --entity person:christopher_nolan
    python scripts/inspect_graph.py --hops 2

Why does this exist?
    Graph quality directly determines retrieval quality.
    Before running Plan 05 evaluation you need to verify:
      - Entities are extracted and deduplicated correctly
      - Relationships connect entities (not dangling)
      - Communities make semantic sense
      - Orphan nodes (entities with no edges) are within acceptable range
    This script gives you that view in under 10 seconds.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

logging.basicConfig(level=logging.WARNING)  # suppress noisy logs for clean output


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inspect the Neo4j knowledge graph")
    p.add_argument(
        "--entity",
        type=str,
        default=None,
        help="Show neighbourhood of this entity_id (e.g. person:christopher_nolan)",
    )
    p.add_argument(
        "--hops",
        type=int,
        default=1,
        help="Traversal depth for --entity (default: 1)",
    )
    p.add_argument(
        "--top-communities",
        type=int,
        default=5,
        help="Number of top communities to display (default: 5)",
    )
    return p.parse_args()


def _bar(value: int, total: int, width: int = 20) -> str:
    """ASCII progress bar for type distributions."""
    filled = int(width * value / total) if total else 0
    return "█" * filled + "░" * (width - filled)


def main() -> None:
    args = parse_args()

    from graphrag_compare.config import Settings
    from graphrag_compare.adapters.persistence.neo4j.connection import (
        connect as neo4j_connect,
        ensure_indexes,
    )
    from graphrag_compare.adapters.persistence.neo4j.graph import Neo4jGraphRepository

    settings = Settings()

    try:
        driver = neo4j_connect(
            settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
        )
        ensure_indexes(driver)
        repo = Neo4jGraphRepository(driver=driver)
    except Exception as exc:
        print(f"ERROR: Cannot connect to Neo4j: {exc}")
        print("Is docker compose up?  Run: docker compose up -d")
        sys.exit(1)

    # ── Entity counts ──────────────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  GRAPH INSPECTION REPORT")
    print("═" * 60)

    entities = repo.get_all_entities()
    relationships = repo.get_all_relationships()

    total_entities = len(entities)
    total_rels = len(relationships)

    type_counts: dict[str, int] = {}
    for e in entities:
        type_counts[e.type] = type_counts.get(e.type, 0) + 1

    rel_type_counts: dict[str, int] = {}
    for r in relationships:
        rel_type_counts[r.type] = rel_type_counts.get(r.type, 0) + 1

    print(f"\n  Entities : {total_entities:,}")
    for etype, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        bar = _bar(count, total_entities)
        print(f"    {etype:<15} {count:>5,}  {bar}  {100*count/total_entities:.1f}%")

    print(f"\n  Relationships : {total_rels:,}")
    for rtype, count in sorted(rel_type_counts.items(), key=lambda x: -x[1]):
        bar = _bar(count, total_rels)
        print(f"    {rtype:<20} {count:>5,}  {bar}  {100*count/total_rels:.1f}%")

    # ── Orphan nodes (entities with no relationships) ─────────────────────────
    # An orphan has no semantic connections — it won't appear in any community
    # and can't be reached by graph traversal from other entities.
    # High orphan % indicates extraction quality issues.
    connected_ids: set[str] = set()
    for r in relationships:
        connected_ids.add(r.source_id)
        connected_ids.add(r.target_id)

    orphan_count = sum(1 for e in entities if e.entity_id not in connected_ids)
    orphan_pct = 100 * orphan_count / total_entities if total_entities else 0
    orphan_status = "⚠️ HIGH" if orphan_pct > 20 else "✓ OK"
    print(f"\n  Orphan nodes  : {orphan_count:,} / {total_entities:,} "
          f"({orphan_pct:.1f}%)  {orphan_status}")
    if orphan_pct > 20:
        print("    → High orphan % suggests extraction quality issues.")
        print("    → Check: are LLM calls succeeding? Run with GRC_LLM_PROVIDER=anthropic.")

    # ── Community stats ────────────────────────────────────────────────────────
    with driver.session() as session:
        result = session.run("""
            MATCH (c:Community)
            RETURN c.community_id AS cid,
                   c.summary AS summary,
                   size(c.member_entity_ids) AS size
            ORDER BY size DESC
        """)
        community_rows = [(r["cid"], r["summary"] or "", r["size"]) for r in result]

    if community_rows:
        sizes = [row[2] for row in community_rows]
        avg_size = sum(sizes) / len(sizes)
        print(f"\n  Communities   : {len(community_rows):,}")
        print(f"    Avg size    : {avg_size:.1f} entities")
        print(f"    Largest     : {sizes[0]:,} entities")
        print(f"    Smallest    : {sizes[-1]:,} entities")
        summarized = sum(1 for _, summ, _ in community_rows if summ)
        print(f"    Summarised  : {summarized:,} / {len(community_rows):,}")

        print(f"\n  Top {args.top_communities} communities (by size):")
        for cid, summary, size in community_rows[: args.top_communities]:
            truncated = summary[:120] + "..." if len(summary) > 120 else summary
            label = truncated if truncated else "[no summary — run build_graph.py]"
            print(f"    {cid}  [{size} members]")
            print(f"      {label}")
    else:
        print("\n  Communities   : 0")
        print("    → Run scripts/build_graph.py to detect communities.")

    # ── Sample traversal ───────────────────────────────────────────────────────
    if args.entity:
        print(f"\n  Traversal: {args.entity}  (hops={args.hops})")
        entity = repo.get_entity_by_id(args.entity)
        if entity is None:
            print(f"    Entity not found: {args.entity}")
        else:
            print(f"    Node: {entity.name} ({entity.type})")
            neighbours = repo.get_neighbors(args.entity, hops=args.hops)
            if neighbours:
                # Group by type for readable output
                by_type: dict[str, list[str]] = {}
                for n in neighbours:
                    by_type.setdefault(n.type, []).append(n.name)
                for ntype, names in sorted(by_type.items()):
                    print(f"    {ntype}: {', '.join(names[:10])}"
                          + (" ..." if len(names) > 10 else ""))
            else:
                print("    No neighbours found (orphan node)")
    else:
        # Auto-pick the most connected entity as the sample
        if connected_ids and entities:
            # find entity with highest degree
            degree: dict[str, int] = {}
            for r in relationships:
                degree[r.source_id] = degree.get(r.source_id, 0) + 1
                degree[r.target_id] = degree.get(r.target_id, 0) + 1
            top_entity_id = max(degree, key=lambda k: degree[k])
            top_entity = repo.get_entity_by_id(top_entity_id)
            if top_entity:
                print(f"\n  Sample traversal (most connected: {top_entity.name})")
                neighbours = repo.get_neighbors(top_entity_id, hops=1)
                by_type: dict[str, list[str]] = {}
                for n in neighbours:
                    by_type.setdefault(n.type, []).append(n.name)
                for ntype, names in sorted(by_type.items()):
                    print(f"    {ntype}: {', '.join(names[:8])}"
                          + (" ..." if len(names) > 8 else ""))

    print("\n" + "═" * 60 + "\n")

    driver.close()


if __name__ == "__main__":
    main()
