# GraphRAG vs. Traditional RAG — Movie Domain Comparison Asset

**Date:** 2026-06-03
**Status:** Design approved, pending spec review
**Type:** Enterprise-ready POC / learning asset

---

## 1. Purpose & Goals

Build a small but enterprise-ready POC that implements **GraphRAG** as the base
retrieval technique and **compares it head-to-head with traditional (vector) RAG**
over the same corpus.

The asset serves two goals:

1. **Learning** — understand the real mechanics of GraphRAG (entity/relationship
   extraction, community detection, local vs. global search) by building them, not
   by hiding them inside a framework.
2. **Comparison** — produce an honest, quantitative scorecard showing where
   GraphRAG beats traditional RAG, where it ties, and what it costs (latency/tokens).

**Domain:** Movies & Entertainment — chosen because communities (collaboration
clusters, franchises, genre scenes) and multi-hop relationships are intuitive and
visually obvious, which makes the GraphRAG advantage easy to see.

**Corpus scope:** ~200 movies selected **across franchises** to make communities
dense and recognizable. **Must include the full Marvel Cinematic Universe** (a
ready-made, instantly-recognizable community with strong shared-actor bridges to
other franchises). Other franchises (e.g., Star Wars, Harry Potter, DC, Lord of the
Rings) fill out the set to create multiple distinct, visibly-clustered communities
plus cross-franchise actor/crew connections for multi-hop questions.

**Hybrid learning approach:** The deliverable is a **custom-built pipeline**.
Microsoft GraphRAG is used as a **reference** for techniques (Leiden community
detection, hierarchical community summarization, local/global search) — studied and
reimplemented cleanly, **not** taken as a runtime dependency. This keeps the system
LLM-agnostic and free of framework baggage while teaching the real mechanics.

### Non-Goals (YAGNI)

- Not a production deployment — runs on a laptop via docker-compose.
- Not a multi-domain platform — movie domain only (schema is swappable, but we
  build one).
- Microsoft GraphRAG is not in the production path (optional one-off study run only).

---

## 2. Architecture

Four layers, with a **provider/infrastructure-agnostic core** as the centerpiece
(hexagonal / clean architecture).

```
PRESENTATION   React + TypeScript SPA
               - Side-by-side query comparison
               - Graph visualization (provenance)
               - Eval dashboard
      | REST / JSON
API            FastAPI (async)
               /query/graphrag  /query/traditional  /query/compare
               /ingest  /eval  /graph/explore
      |
CORE/DOMAIN    Provider-agnostic. Zero knowledge of FastAPI/React/vendor.
               - Ingestion Pipeline
               - GraphRAG Pipeline
               - Traditional RAG Pipeline
               - LLM Provider Abstraction (port)
               - Embedding Provider Abstraction (port)
               - Evaluation Engine
      |
DATA           - Neo4j (knowledge graph)
               - Milvus (vector embeddings)
               - SQLite (metadata, eval results, query logs) [behind repository iface]
               - Local filesystem (raw documents)
```

**Key principle:** The core has zero knowledge of FastAPI, React, or any specific
LLM/DB vendor. Everything external sits behind a port (interface). This is what
makes it enterprise-ready and swappable — run it as a library, CLI, or behind the
API; swap Claude for local Llama without touching pipeline logic.

---

## 3. Ingestion Pipeline (shared foundation)

Offline batch job. Feeds **both** RAG approaches from the **same text corpus** so
the comparison is fair.

```
Wikipedia film/person articles (+ TMDB overviews)
   |
1. PARSE & NORMALIZE   clean text, preserve structure, capture metadata
   |
2. CHUNK               structure-aware (sections/paragraphs), keep provenance
                       {source_id, section, char_range}
   |
   +-----------------------+--------------------------+
   v                       v                          v
3a. EMBED            3b. EXTRACT ENTITIES/RELATIONS   3c. STORE RAW
   (both pipelines)      (GraphRAG only)               (SQLite + FS)
   bge-m3 -> Milvus      LLM extracts movie entities
                         & relationships -> Neo4j
   |
4. BUILD COMMUNITIES (GraphRAG only)
   Leiden clustering -> LLM summary per community -> Neo4j
```

### Movie Entity / Relationship Schema

| Entity types | Relationship types |
|---|---|
| `Person` (Actor, Director, Writer, Producer) | `ACTED_IN`, `DIRECTED`, `WROTE`, `PRODUCED` |
| `Movie` | `BELONGS_TO_GENRE`, `PRODUCED_BY` (studio) |
| `Studio` | `PLAYED_CHARACTER`, `PART_OF_COLLECTION` (franchise) |
| `Genre`, `Character`, `Award` | `WON` / `NOMINATED_FOR` |

Expected emergent communities: collaboration clusters (recurring actor–director
teams), franchises (Marvel, Star Wars), genre scenes, national cinemas.

### Key Decisions

- **Structure-aware chunking** — chunk along natural article/section boundaries to
  preserve meaning, not blind fixed-token splits.
- **Graph is extracted from text by the LLM** — NOT bulk-imported from TMDB's
  structured tables. Both pipelines consume the same text; only retrieval strategy
  differs. This keeps the comparison honest and teaches the extraction mechanics.
- **TMDB structured data = ground-truth for eval only** (e.g., "did the LLM
  correctly find that Nolan directed Inception?"). Free accuracy signal.
- **Embeddings:** `BAAI/bge-m3` (sentence-transformers) by default, behind the
  embedding provider abstraction. Zero API cost; swappable.
- **Idempotent & resumable** — ingestion tracks state in SQLite; failed runs resume;
  re-ingest updates rather than duplicates.

---

## 4. GraphRAG Query Pipeline

Two search modes (technique borrowed from Microsoft GraphRAG):

```
                       User question
                            |
            +---------------+---------------+
            v                               v
      LOCAL SEARCH                    GLOBAL SEARCH
  (entity-centric, multi-hop)   (thematic / aggregate)
  1. Find entry entities via    1. Take community summaries (top-K/all)
     vector + name match        2. MAP: LLM each summary -> partial answer
  2. Walk graph 1-2 hops        3. REDUCE: combine partials
  3. Gather connected entities, 4. Synthesize final answer
     relationships, attached
     text chunks
  4. Assemble context
            |                               |
            +---------------+---------------+
                            v
              LLM synthesizes answer +
              provenance {entities, relationships,
              source chunks, community}
```

- **Local search** wins multi-hop / entity questions ("who connects X and Y").
- **Global search** wins thematic questions whose answer lives in no single chunk —
  traditional RAG fundamentally cannot answer these. Strongest demo moment.
- **Query router:** automatic (LLM/heuristic classification) **plus a manual
  local/global toggle in the UI** for learning/override.
- **Provenance is a first-class output** — drives graph visualization and provides
  enterprise-grade auditability/explainability.

---

## 5. Traditional RAG Pipeline (baseline)

Deliberately a **clean, competent, standard** implementation — not a strawman. A
fair baseline is required for an honest comparison.

```
User question
  1. Embed query (same model as ingestion)
  2. Vector similarity search in Milvus -> top-K chunks
  3. (optional) cross-encoder re-rank
  4. Stuff chunks into prompt -> LLM synthesizes answer
  5. Return answer + source chunks (provenance)
```

Same embedding model, same LLM, same corpus as GraphRAG. **Only the retrieval
strategy differs** — one variable changes.

---

## 6. Comparison & Evaluation Framework

### Endpoints / Engine

```
/query/compare    runs question through BOTH pipelines in parallel;
                  returns {graphrag_result, traditional_result} each with
                  answer + provenance + latency + tokens

Eval Engine       - runs full golden set through both pipelines
                  - computes metrics (below)
                  - LLM-as-judge + TMDB ground-truth
                  - persists every run to SQLite (history/trends)
```

### Golden Set — 50 questions = 25 fixed + 25 dynamic

**6 categories:**

| # | Category | What it tests | Expected winner |
|---|----------|---------------|-----------------|
| A | Single-hop / factual | Baseline, info in one chunk | Tie |
| B | Multi-hop / relational | Connecting entities across docs | GraphRAG (local) |
| C | Global / thematic | Aggregating across corpus | GraphRAG (global); RAG fails |
| D | Negative / out-of-corpus | Abstain vs. hallucinate | Tie |
| E | Temporal | Ordering / between-events reasoning | GraphRAG |
| F | Comparative | Contrast two entities/subgraphs | GraphRAG |

**Example questions:**

- **A:** "Who directed *Inception*?" / "What year was *Pulp Fiction* released?"
- **B:** "Which actors have worked with both Christopher Nolan and Quentin
  Tarantino?" / "How is Leonardo DiCaprio connected to Kevin Bacon?"
- **C:** "What are the major recurring collaboration groups in the corpus?" /
  "Which directors form the most tightly-connected creative circles?"
- **D:** "Who directed *[nonexistent film]*?" / "What was Nolan's 2050 film?"
- **E:** "Which came first, *The Dark Knight* or *Inception*, and what did Nolan make
  between them?"
- **F:** "Compare the typical collaborators of Scorsese vs. Tarantino."

**25 fixed** — hand-curated across A–F with vetted expected answers. Stable demo +
regression suite.

**25 dynamic** — auto-generated from the graph via templates seeded by real
paths/facts, with ground-truth computed directly from the graph. Examples:
- Multi-hop: "Which actors worked with both {director_X} and {director_Y}?"
- Temporal: "What did {person} release between {year_A} and {year_B}?"
Tests robustness at volume and generalization beyond cherry-picked questions.

### Metrics

- **Faithfulness** (grounded, no hallucination)
- **Answer relevance**
- **Context precision / recall**
- **Multi-hop accuracy** (exact-match vs. TMDB ground-truth, category B)
- **Latency** & **token cost** (the honest trade-off)

### Dashboard

UI shows per-category win rates and the cost trade-off. The honest scorecard
("GraphRAG wins multi-hop & global, ties on single-hop, costs more tokens") IS the
asset's deliverable.

---

## 7. Software Testing Strategy

pytest, TDD where practical.

- **Unit:** chunker preserves provenance; provider abstraction normalizes output;
  entity-extraction parser handles malformed LLM JSON; Leiden assignment
  deterministic for fixed seed.
- **Integration:** ingest tiny 3-movie fixture -> assert expected nodes/edges in
  Neo4j; embed -> assert vectors in Milvus; query -> assert provenance well-formed.
- **Contract:** API endpoints return agreed JSON schema (frontend stability).
- **Eval-as-test:** golden set runs in CI as a regression gate; faithfulness below
  threshold flags the build.

---

## 8. Scaling & Deployment

Build small, design for big. Every boundary drawn so production scaling needs no
rewrite.

| Concern | POC | Production path (no rewrite) |
|---|---|---|
| Packaging | docker-compose (api, neo4j, milvus, frontend) | Helm -> Kubernetes |
| Metadata DB | SQLite | PostgreSQL (swap behind repository iface) |
| LLM/Embeddings | Provider abstraction, local default | Azure OpenAI / Bedrock / vLLM |
| Ingestion | Sync batch script | Queue + workers (Celery/Arq) |
| API | Single FastAPI process | Horizontal scale behind LB (stateless) |
| Vector store | Milvus standalone | Milvus cluster / Zilliz Cloud |
| Graph store | Neo4j Community | Neo4j cluster / AuraDB |
| Config | `.env` | Secrets manager + per-env config |

**Enterprise-ready from day one (cheap now, painful to retrofit):**

1. Clean hexagonal boundaries — core has zero infra knowledge.
2. Provider abstraction — swap LLM/embeddings via config.
3. Repository pattern for all data stores.
4. Stateless API — horizontal scaling for free.
5. Provenance/auditability baked into every answer.
6. Structured logging + config-driven (OpenTelemetry-friendly).
7. Idempotent, resumable ingestion.

---

## 9. Tech Stack

- **Backend:** Python 3.11+, FastAPI (async)
- **Core:** clean architecture, Pydantic models, provider/repository abstractions
- **Stores:** Neo4j (graph), Milvus (vectors), SQLite (metadata/eval)
- **Graph algos:** Leiden community detection (`graspologic` or `igraph`)
- **Embeddings:** `BAAI/bge-m3` (sentence-transformers) default
- **Frontend:** React + TypeScript (comparison view, graph viz, eval dashboard)
- **Testing:** pytest (unit/integration/contract + eval-as-regression)
- **Packaging:** docker-compose
- **Data:** Wikipedia articles (corpus) + TMDB (enrichment + ground-truth)

---

## 10. Open Items for Implementation Planning

- ~~Concrete movie corpus scope~~ — RESOLVED: ~200 films across franchises,
  including the full Marvel Cinematic Universe (see §1). Remaining detail: exact
  franchise mix to reach 200 and how many connected person nodes that implies.
- Cross-encoder re-ranker choice (optional in baseline).
- Exact provenance JSON schema (drives both UI and contract tests).
- Graph visualization library final pick (`react-force-graph` vs. alternatives).
