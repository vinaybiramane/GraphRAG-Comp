# Plan 03 — Graph Construction

**Predecessor:** Plan 02 (Ingestion Pipeline) — merged to master  
**Spec ref:** `docs/superpowers/specs/2026-06-03-graphrag-movie-asset-design.md` §4 (Graph Construction)

---

## Goal

Plan 02 left us with ingestion machinery that can chunk, embed, and extract
entities/relationships per document — but it never assembles the full graph.
Plan 03 completes the graph construction phase:

1. **Schema enforcement** — filter hallucinated entity/rel types at extraction
2. **Bulk read methods** on `GraphRepository` — so we can read back what Neo4j has
3. **Neo4j indexes** — fast lookups at scale (200 movies × ~50 entities each)
4. **`GraphBuilder` service** — reads all entities/rels, runs Leiden, stores communities
5. **`scripts/build_graph.py`** — CLI to run graph construction after ingestion
6. **`scripts/inspect_graph.py`** — debugging/QA tool for graph health

After this plan, running `ingest.py` + `build_graph.py` produces a fully
queryable knowledge graph with community summaries — the prerequisite for Plan 04
(retrieval pipelines).

---

## Why separate ingestion from graph construction?

Ingestion (Plan 02) is **per-document and resumable** — it processes one movie at
a time and can restart mid-corpus. Community detection is **global** — Leiden needs
to see the whole entity graph before it can detect clusters. Merging them would
force re-running Leiden after every single document, which is wasteful.

The correct split:
```
scripts/ingest.py          → per-document: fetch → chunk → embed → extract
scripts/build_graph.py     → global: read all entities → Leiden → summarize → store
```

`build_graph.py` is idempotent: re-running it replaces existing Community nodes
with freshly detected ones.

---

## Tasks

### Task 1 — Extend GraphRepository port + Neo4j adapter (bulk reads)

**Files:**
- `src/graphrag_compare/core/ports/repositories.py`
- `src/graphrag_compare/adapters/persistence/neo4j/graph.py`

**What to add to the port:**
```python
def get_all_entities() -> list[Entity]: ...
def get_all_relationships() -> list[Relationship]: ...
def get_entity_by_id(entity_id: str) -> Entity | None: ...
def get_entity_count() -> int: ...
def get_relationship_count() -> int: ...
```

**Why these methods?**  
`GraphBuilder` needs to read back *all* entities and relationships to build the
networkx graph for Leiden. The count methods are for the inspection script and
progress logging. These are read-only operations — they never existed in Plan 02
because ingestion only writes.

**Neo4j Cypher for `get_all_entities`:**
```cypher
MATCH (e) WHERE e.entity_id IS NOT NULL
RETURN e.entity_id AS entity_id, e.name AS name, labels(e)[0] AS type
```

**Neo4j Cypher for `get_all_relationships`:**
```cypher
MATCH (src)-[r]->(tgt)
WHERE src.entity_id IS NOT NULL AND tgt.entity_id IS NOT NULL
  AND NOT type(r) = 'Community'
RETURN r.relationship_id AS relationship_id,
       src.entity_id AS source_id,
       tgt.entity_id AS target_id,
       type(r) AS type,
       r.evidence_chunk_ids AS evidence_chunk_ids
```

---

### Task 2 — Neo4j indexes

**Files:**
- `src/graphrag_compare/adapters/persistence/neo4j/connection.py`

**Why indexes?**  
Without indexes, Neo4j does a full scan for every `MATCH (e {entity_id: $id})`.
With 200 movies × ~30 entities each = ~6000 nodes, and Cypher merges for every
chunk → every relationship upsert does two lookups. An index on `entity_id`
makes each lookup O(log n) instead of O(n).

**Indexes to create:**
```cypher
CREATE INDEX entity_id_index IF NOT EXISTS
FOR (e:Person|Movie|Studio|Genre|Character|Award)
ON (e.entity_id)

CREATE INDEX entity_name_index IF NOT EXISTS  
FOR (e:Person|Movie|Studio|Genre|Character|Award)
ON (e.name)
```

Because Neo4j 5.x doesn't support multi-label indexes in the same syntax, we
create per-label indexes via a helper that runs CREATE INDEX for each label.

---

### Task 3 — Schema enforcement in extractor

**Files:**
- `src/graphrag_compare/ingestion/extractor.py`

**What to add:**
```python
VALID_ENTITY_TYPES = frozenset({"Person", "Movie", "Studio", "Genre", "Character", "Award"})
VALID_RELATIONSHIP_TYPES = frozenset({
    "ACTED_IN", "DIRECTED", "WROTE", "PRODUCED",
    "BELONGS_TO_GENRE", "PRODUCED_BY", "PLAYED_CHARACTER",
    "PART_OF_COLLECTION", "WON", "NOMINATED_FOR",
})
```

Filter extracted entities/relationships that fall outside these sets. Log at
DEBUG level (not WARNING — these are expected with LLM extraction).

**Why do this?**  
Without enforcement the LLM occasionally returns types like `"Film"` (should be
`"Movie"`), `"Director"` (should be `"Person"` with DIRECTED edge), or
`"Concept"` (not in schema). These become orphan nodes in Neo4j with no
consistent label, breaking Cypher queries that match on specific labels like
`MATCH (m:Movie)`.

---

### Task 4 — `GraphBuilder` service

**Files:**
- `src/graphrag_compare/graph/__init__.py` (empty)
- `src/graphrag_compare/graph/builder.py`

**Interface:**
```python
@dataclass
class BuildStats:
    entity_count: int
    relationship_count: int
    community_count: int
    summarized_count: int

class GraphBuilder:
    def __init__(self, graph_repo, llm, config): ...
    def build(self) -> BuildStats: ...
```

**`build()` algorithm:**
1. Read all entities + relationships from `graph_repo`
2. Log counts — useful to see how extraction went
3. Build `CommunityGraph(nodes=[entity_ids], edges=[(src, tgt)])`
4. Call `detect_communities(graph)` → list of Community objects
5. For each community with `len(members) >= min_community_size`:
   - Look up entity objects from the entity list
   - Call `CommunitySummarizer.summarize(community, entities)`
   - Upsert the summarized community back to Neo4j
6. Return `BuildStats`

**Config:**
```python
@dataclass
class GraphBuilderConfig:
    min_community_size: int = 3      # skip singleton/pair communities
    summarize_top_k: int = 50        # only summarize top-k largest communities
    # Why cap at 50? Each summary = 1 LLM call. 200 communities × ~$0.003 = $0.60.
    # Large communities are the ones users query about anyway.
```

---

### Task 5 — `scripts/build_graph.py`

**What it does:**
1. Connects to Neo4j
2. Wires LLM from config (real Anthropic or fake)
3. Instantiates `GraphBuilder`
4. Calls `builder.build()`
5. Prints `BuildStats` summary

**CLI flags:**
```
python scripts/build_graph.py                    # run full community build
python scripts/build_graph.py --dry-run          # detect communities, skip LLM summaries
python scripts/build_graph.py --min-size 5       # override min community size
python scripts/build_graph.py --top-k 20         # only summarize top 20 communities
```

---

### Task 6 — `scripts/inspect_graph.py`

**What it prints:**
```
=== Graph Summary ===
Entities   : 5842  (Person: 2100, Movie: 180, Studio: 45, Genre: 22, Character: 890, Award: 210)
Relationships: 8431 (ACTED_IN: 3200, DIRECTED: 195, WROTE: 410, ...)
Communities: 47
  Avg size : 8.3 entities
  Largest  : 62 entities
  Smallest : 3 entities

=== Top 5 Communities (by size) ===
c0 [62 members]: "This community represents the Marvel Cinematic Universe..."
c1 [48 members]: "This community represents Christopher Nolan's filmography..."
...

=== Sample Traversal ===
Neighbors of person:christopher_nolan (2 hops):
  movie:inception, movie:dark_knight, movie:interstellar, ...

=== Orphan Nodes ===
Nodes with no relationships: 234 (4.0%)
```

**Why an inspection script?**  
Graph quality directly affects retrieval quality. Before running evaluation (Plan 05),
we need to verify: entities are deduplicated, relationships are connected, communities
make semantic sense. This script is a sanity-check that can be re-run after any
re-ingestion.

---

### Task 7 — Tests

**New test files:**
- `tests/graph/__init__.py`
- `tests/graph/test_builder.py`

**Tests in `test_builder.py`:**
1. `test_build_empty_graph` — returns zeros when no entities exist
2. `test_build_detects_communities` — 6 entities forming 2 obvious clusters → 2 communities
3. `test_build_skips_small_communities` — community with 2 members skipped when min_size=3
4. `test_build_summarizes_top_k_only` — only top 2 communities summarized when top_k=2
5. `test_build_returns_stats` — BuildStats fields populated correctly

**Update existing tests:**
- `tests/ingestion/test_extractor.py` — add tests for schema enforcement:
  - `test_valid_entities_pass_through`
  - `test_invalid_entity_type_filtered_out`
  - `test_invalid_relationship_type_filtered_out`

- `tests/adapters/persistence/neo4j/test_neo4j_graph.py` — mock tests for:
  - `test_get_all_entities`
  - `test_get_all_relationships`
  - `test_get_entity_count`

---

## Acceptance criteria

- [ ] `pytest tests/ --ignore=tests/ingestion/test_communities.py` passes (≥ 75 tests)
- [ ] `scripts/inspect_graph.py --help` runs without error
- [ ] `scripts/build_graph.py --help` runs without error
- [ ] `GraphBuilder.build()` tested with fake data, returns correct `BuildStats`
- [ ] Extractor silently drops entities/rels outside the schema
- [ ] Neo4j adapter exposes `get_all_entities()` and `get_all_relationships()`

---

## What Plan 04 depends on from this plan

| Capability | Used by |
|---|---|
| `get_community_summaries()` | GraphRAG global search |
| `get_neighbors()` | GraphRAG local search |
| `get_all_entities()` | entity resolution at query time |
| Community nodes in Neo4j | global search context window |
| `inspect_graph.py` output | baseline metrics for evaluation |
