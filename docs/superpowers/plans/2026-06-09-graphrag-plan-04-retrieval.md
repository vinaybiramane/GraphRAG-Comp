# Plan 04 — Retrieval Pipelines

**Predecessor:** Plan 03 (Graph Construction) — merged to master
**Spec ref:** §4 (GraphRAG Query Pipeline) and §5 (Traditional RAG Pipeline)

---

## Goal

Build all three retrieval modes that Plan 05 (Evaluation) will benchmark:

| Pipeline | Technique | Wins on |
|---|---|---|
| Traditional RAG | BM25 + vector hybrid | Factual single-hop |
| GraphRAG Local Search | Entity traversal + chunk evidence | Multi-hop, relational |
| GraphRAG Global Search | MAP-REDUCE over community summaries | Thematic, aggregate |

Plus a **Query Router** that classifies questions into the appropriate mode
(heuristic rules + optional LLM override).

All pipelines return a `QueryResult` model with `answer + provenance + latency + tokens`
so Plan 05 can compare them on identical inputs.

---

## Why three pipelines?

The scorecard only has meaning if we test the right pipeline against the right
question type.  Routing matters:

- Global search on "Who directed Inception?" is wasteful and imprecise — no
  community summary answers that.
- Local search on "What are the major collaboration groups in the corpus?" will
  fail — those groups are only visible when you have the whole graph.
- Traditional RAG on "Which actors worked with both Nolan AND Feige?" returns one
  random chunk mentioning one of them — multi-hop context is split across many chunks
  that vector similarity can't bridge.

The router isn't just a convenience; it's required to fairly compare the techniques.

---

## Tasks

### Task 1 — QueryResult model + RetrievalPipeline port

**Files:**
- `src/graphrag_compare/core/models.py` — add `QueryResult`
- `src/graphrag_compare/core/ports/retrieval.py` — new `RetrievalPipeline` Protocol

**QueryResult fields:**
```python
class QueryResult(BaseModel):
    answer: str
    provenance: Provenance
    pipeline: str          # "traditional_rag" | "graphrag_local" | "graphrag_global"
    latency_ms: float
    tokens_used: int
    context_chunks: list[str]   # chunk texts fed to LLM (for eval faithfulness check)
```

**Why `context_chunks` in the model?**
Plan 05 evaluation needs to measure faithfulness (did the answer stay grounded in
the retrieved context?). The LLM-as-judge needs to see exactly what text the
pipeline saw — `context_chunks` provides that without re-running the retrieval.

**RetrievalPipeline Protocol:**
```python
class RetrievalPipeline(Protocol):
    def query(self, question: str) -> QueryResult: ...
```
Plan 06 (API layer) calls either pipeline through this single interface.

---

### Task 2 — Extend ports + implementations

**ChunkRepository additions:**
- `get_by_ids(chunk_ids: list[str]) -> list[Chunk]` — bulk fetch after vector search
- `search_bm25(query: str, top_k: int) -> list[tuple[str, float]]` — (chunk_id, score)

**GraphRepository additions:**
- `search_entities_by_name(query: str, top_k: int) -> list[Entity]` — entry-point resolution for local search
- `get_entity_relationships(entity_id: str) -> list[Relationship]` — get all edges for an entity (source or target)

**SQLite FTS5 virtual table:**
Add to `connection.py` schema:
```sql
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    text,
    content='chunks',
    content_rowid='rowid'
);
CREATE TRIGGER IF NOT EXISTS chunks_fts_insert
    AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, chunk_id, text)
    VALUES (new.rowid, new.chunk_id, new.text);
END;
```

Why FTS5 trigger instead of manual sync?
SQLite FTS5 requires the virtual table to be explicitly populated — it does NOT
auto-index the underlying table. A trigger fires on every INSERT INTO chunks so the
FTS5 index stays in sync transparently. BM25 scoring is then available for free via
`bm25(chunks_fts)`.

**Neo4j `search_entities_by_name`:**
```cypher
MATCH (e) WHERE e.entity_id IS NOT NULL
  AND toLower(e.name) CONTAINS toLower($query)
RETURN e.entity_id, e.name, labels(e)[0] AS type
LIMIT $top_k
```

**Neo4j `get_entity_relationships`:**
```cypher
MATCH (e {entity_id: $entity_id})-[r]-(other)
WHERE other.entity_id IS NOT NULL
RETURN r.relationship_id, e.entity_id AS source_id,
       other.entity_id AS target_id, type(r) AS type,
       r.evidence_chunk_ids
```

---

### Task 3 — Traditional RAG pipeline

**File:** `src/graphrag_compare/retrieval/traditional.py`

**Algorithm:**
1. Embed query → 1024-dim vector
2. Vector search (Milvus) → top-15 results with scores
3. BM25 search (SQLite FTS5) → top-15 results with scores
4. Reciprocal Rank Fusion (RRF) → merged ranking:
   `score(chunk) = Σ 1/(60 + rank_in_list_i)`
5. Take top-`retrieval_top_k` (default 8) unique chunks
6. Fetch full chunk text via `get_by_ids`
7. Build prompt: system (answer using context only) + user (question + context)
8. LLM `complete()` → answer
9. Return `QueryResult`

**Why RRF not weighted average?**
RRF is parameter-free (constant 60 is standard) and robust — it doesn't require
knowing the scale of BM25 vs cosine scores, which differ wildly (BM25: negative
floats; cosine: 0–1). It also naturally handles the case where one search returns
nothing for a given query.

---

### Task 4 — GraphRAG Local Search

**File:** `src/graphrag_compare/retrieval/graphrag_local.py`

**Algorithm:**
1. **Entity resolution** — find entry-point entities:
   a. `search_entities_by_name(question)` — text match on entity names
   b. Embed query → vector search → top-5 chunks → entity_ids from those chunks' relationships
   c. Combine and deduplicate; take top-3 entry entities
2. **Graph traversal** — for each entry entity:
   `get_neighbors(entity_id, hops=2)` → list of neighbor entities
3. **Relationship context** — for each entry + neighbor entity:
   `get_entity_relationships(entity_id)` → list of Relationship objects with `evidence_chunk_ids`
4. **Chunk collection** — gather all `evidence_chunk_ids` from relationships + vector search fallback
5. **Deduplicate + rank** — unique chunk_ids, prefer those with more relationship references
6. **Fetch text** — `get_by_ids(top_k chunk_ids)`
7. **Build rich prompt**:
   ```
   Entities: Christopher Nolan (Person), Inception (Movie), ...
   Relationships: Christopher Nolan DIRECTED Inception, ...
   Source text:
   [chunk 1]: ...
   [chunk 2]: ...
   Question: ...
   ```
8. LLM answer → `QueryResult` with entity + relationship + chunk provenance

**Why include entity/relationship context in the prompt?**
The LLM already "knows" that DIRECTED means the person made the film. But stating
"Christopher Nolan DIRECTED Inception" explicitly in the prompt:
- Prevents reliance on training data (grounding)
- Makes multi-hop reasoning explicit: the model can see the path, not infer it
- Enables the provenance graph visualization in Plan 07

---

### Task 5 — GraphRAG Global Search

**File:** `src/graphrag_compare/retrieval/graphrag_global.py`

**Algorithm (MAP-REDUCE):**
1. **Load community summaries** — `get_community_summaries(top_k=config.community_top_k)` → list of prose summaries
2. **MAP phase** — for each summary, ask LLM:
   ```
   Given this community description: [summary]
   Is it relevant to the question: [question]?
   If yes, provide a partial answer (1-2 sentences). If no, respond IRRELEVANT.
   ```
3. **Filter** — drop IRRELEVANT responses
4. **REDUCE phase** — combine partial answers:
   ```
   Here are partial answers from different knowledge clusters:
   [partial1] ... [partialN]
   Question: [question]
   Synthesize a comprehensive final answer.
   ```
5. Return `QueryResult` with community_ids provenance

**Why MAP-REDUCE not a single big prompt?**
A single prompt with 50 community summaries × 200 words = 10,000 tokens input
on every query. MAP-REDUCE is more token-efficient: MAP filters down to only the
relevant communities (typically 3-8 out of 50), then REDUCE synthesizes just those.
It also lets the MAP phase run in parallel (future optimization).

**Config:**
```python
@dataclass
class GlobalSearchConfig:
    community_top_k: int = 20       # how many summaries to consider
    # Why 20 not all? Summaries are sorted by community size (largest first).
    # Small communities rarely answer thematic questions.
```

---

### Task 6 — Query Router

**File:** `src/graphrag_compare/retrieval/router.py`

**Three routing modes:**
```python
class RouteMode(str, Enum):
    LOCAL  = "local"
    GLOBAL = "global"
    AUTO   = "auto"    # heuristic decides
```

**Heuristic rules (in order):**

| Rule | Pattern | Route to |
|---|---|---|
| Aggregate | starts with: "what are", "describe", "list all", "which groups", "overview of", "compare .* vs", "how many overall" | global |
| Global keyword | contains: "community", "overall", "in general", "across all", "major themes", "most common", "tend to" | global |
| Specific entity | contains a word with mixed case / proper-noun shape AND <15 words | local |
| Short specific | ≤12 words with Who/When/Where/Which/How | local |
| Default | any other question | local |

**Why heuristic first, not LLM?**
A routing LLM call adds latency and cost to every query before any retrieval happens.
Heuristics handle 90%+ of cases correctly for this domain. An LLM override is
supported via `force_mode` parameter so callers can always bypass routing.

---

### Task 7 — Tests

**New files:**
- `tests/retrieval/__init__.py`
- `tests/retrieval/test_traditional_rag.py`
- `tests/retrieval/test_graphrag_local.py`
- `tests/retrieval/test_graphrag_global.py`
- `tests/retrieval/test_router.py`
- `tests/adapters/persistence/test_sqlite_chunks_fts.py` (FTS5 tests)

**Key test scenarios:**
- Traditional: vector + BM25 each return results; RRF correctly merges them
- Traditional: when BM25 returns nothing, vector results still used
- Local: entity found → traversal → chunks assembled → QueryResult has entity provenance
- Local: entity NOT found → falls back to pure vector search gracefully
- Global: MAP filters IRRELEVANT responses; REDUCE called with remaining partials
- Global: empty community list → returns graceful empty answer
- Router: aggregate patterns → global; specific entity/short questions → local

---

## Acceptance criteria

- [ ] `pytest tests/ --ignore=tests/ingestion/test_communities.py` passes (≥ 110 tests)
- [ ] `TraditionalRAGPipeline.query()` returns `QueryResult` with non-empty answer
- [ ] `GraphRAGLocalSearch.query()` returns `QueryResult` with entity provenance
- [ ] `GraphRAGGlobalSearch.query()` returns `QueryResult` with community provenance
- [ ] `QueryRouter` routes correctly on the 6 canonical question patterns
- [ ] All three satisfy `RetrievalPipeline` Protocol

---

## What Plan 05 depends on from this plan

| Interface | Used by |
|---|---|
| `RetrievalPipeline.query(question) -> QueryResult` | Runs both pipelines per eval question |
| `QueryResult.context_chunks` | LLM-as-judge faithfulness check |
| `QueryResult.provenance` | Context recall metric |
| `QueryResult.tokens_used` | Cost comparison |
| `QueryResult.latency_ms` | Latency comparison |
| `QueryRouter` | Auto-routes eval questions to expected pipeline |
