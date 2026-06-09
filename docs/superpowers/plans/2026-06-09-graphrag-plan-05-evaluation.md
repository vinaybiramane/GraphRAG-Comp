# Plan 05 — Evaluation Framework

**Predecessor:** Plan 04 (Retrieval Pipelines) — merged to master
**Spec ref:** §6 (Comparison & Evaluation Framework)

---

## Goal

Build the machinery that produces the honest quantitative scorecard showing:
- Where GraphRAG beats traditional RAG (multi-hop, global/thematic)
- Where they tie (single-hop factual)
- What the cost difference is (latency, tokens)

Components:
1. **Eval models** — EvalQuestion, EvalResult, Scorecard
2. **Golden question fixtures** — 25 hand-curated questions across 6 categories
3. **LLM judge** — faithfulness + relevance scoring (0-1 floats)
4. **Metrics** — per-result and aggregate
5. **SQLite eval persistence** — every run stored for trend analysis
6. **Evaluation runner** — orchestrates both pipelines over a question set
7. **Scorecard generator** — per-category win rates, cost comparison table
8. **Dynamic question generator** — 25 graph-seeded questions with ground truth
9. **`scripts/run_eval.py`** CLI

---

## Tasks

### Task 1 — Eval models (`eval/models.py`)

```python
class Category(str, Enum):
    A = "A"   # Single-hop factual
    B = "B"   # Multi-hop relational
    C = "C"   # Global thematic
    D = "D"   # Negative (out-of-corpus)
    E = "E"   # Temporal
    F = "F"   # Comparative

@dataclass
class EvalQuestion:
    question_id: str
    question: str
    category: Category
    expected_mode: str          # "local" | "global"
    ground_truth: str           # expected answer or key facts
    ground_truth_entities: list[str]   # entity names that must appear

@dataclass
class JudgeScore:
    faithfulness: float         # 0-1
    relevance: float            # 0-1
    reasoning: str              # judge's brief explanation

@dataclass
class EvalResult:
    question: EvalQuestion
    pipeline: str
    query_result: QueryResult
    judge_score: JudgeScore
    entity_hit_rate: float      # fraction of ground_truth_entities found in answer

@dataclass
class CategoryMetrics:
    category: Category
    pipeline: str
    avg_faithfulness: float
    avg_relevance: float
    avg_entity_hit_rate: float
    avg_latency_ms: float
    avg_tokens: float
    n: int

@dataclass
class Scorecard:
    run_id: str
    timestamp: str
    per_category: list[CategoryMetrics]
    winner_per_category: dict[str, str]    # category → winning pipeline
    overall_faithfulness: dict[str, float] # pipeline → score
    overall_relevance: dict[str, float]
    cost_comparison: dict[str, float]      # pipeline → avg tokens
```

---

### Task 2 — Golden question fixtures (`eval/fixtures.py`)

25 hand-curated questions (categories A–F, 4–5 per category).

Why hard-code them instead of loading from file?
The golden set is part of the codebase — it's a regression suite, not user data.
Version-controlling it as Python means it's type-safe, refactorable, and visible
in code review. No extra file format or loader needed.

---

### Task 3 — LLM judge (`eval/judge.py`)

The judge evaluates each `(question, answer, context_chunks)` triple.

**Faithfulness prompt:**
```
Given the question and the context provided to the model, rate how faithful
the answer is to the context (1=hallucination, 5=fully grounded).
Answer with: SCORE: <1-5>\nREASON: <one sentence>
```

**Relevance prompt:**
```
Given the question, rate how well the answer addresses it
(1=completely off topic, 5=directly and completely answers it).
Answer with: SCORE: <1-5>\nREASON: <one sentence>
```

Raw 1-5 scores are normalised to 0-1 by dividing by 5.

Why LLM-as-judge instead of BLEU/ROUGE?
BLEU and ROUGE measure n-gram overlap — they would penalise GraphRAG for
using synonyms or paraphrasing. An LLM judge evaluates meaning, which is what
we care about for QA systems. It also handles the case where two correct
answers are worded differently.

---

### Task 4 — SQLite eval persistence

Add `eval_results` table to `connection.py` schema.
Add `EvalRepository` to ports + SQLiteEvalRepository adapter.

```sql
CREATE TABLE IF NOT EXISTS eval_results (
    result_id      TEXT PRIMARY KEY,
    run_id         TEXT NOT NULL,
    timestamp      TEXT NOT NULL,
    pipeline       TEXT NOT NULL,
    question_id    TEXT NOT NULL,
    category       TEXT NOT NULL,
    question       TEXT NOT NULL,
    answer         TEXT NOT NULL,
    faithfulness   REAL,
    relevance      REAL,
    entity_hit_rate REAL,
    latency_ms     REAL,
    tokens_used    INTEGER,
    ground_truth   TEXT,
    context_chunks TEXT    -- JSON array of chunk texts
);
CREATE INDEX IF NOT EXISTS idx_eval_run ON eval_results(run_id);
CREATE INDEX IF NOT EXISTS idx_eval_pipeline ON eval_results(pipeline, category);
```

---

### Task 5 — Evaluation runner (`eval/runner.py`)

```python
class EvaluationRunner:
    def run(
        self,
        questions: list[EvalQuestion],
        pipelines: dict[str, RetrievalPipeline],
        run_id: str | None = None,
    ) -> list[EvalResult]:
        ...
```

For each question × pipeline:
1. Call `pipeline.query(question.question)` → QueryResult
2. Call `judge.score(question, result)` → JudgeScore
3. Compute entity_hit_rate from ground_truth_entities
4. Persist EvalResult to SQLite
5. Return all results

---

### Task 6 — Scorecard generator (`eval/scorecard.py`)

Reads `list[EvalResult]` and produces a `Scorecard` plus a formatted text table:

```
╔══════════════════════════════════════════════════════════════════════╗
║  EVALUATION SCORECARD                                                ║
╠══════════╦══════════════╦══════════════╦══════════════╦═════════════╣
║ Category ║ Pipeline     ║ Faithfulness ║ Relevance    ║ Winner      ║
╠══════════╬══════════════╬══════════════╬══════════════╬═════════════╣
║ A Single ║ traditional  ║ 0.82         ║ 0.79         ║ TIE         ║
║          ║ graphrag_loc ║ 0.83         ║ 0.80         ║             ║
╠══════════╬══════════════╬══════════════╬══════════════╬═════════════╣
║ B Multi  ║ traditional  ║ 0.71         ║ 0.65         ║ GRAPHRAG    ║
║          ║ graphrag_loc ║ 0.84         ║ 0.82         ║             ║
╠══════════╬══════════════╬══════════════╬══════════════╬═════════════╣
║ C Global ║ traditional  ║ 0.60         ║ 0.55         ║ GRAPHRAG    ║
║          ║ graphrag_glb ║ 0.88         ║ 0.85         ║             ║
...
```

---

### Task 7 — Dynamic question generator (`eval/generator.py`)

Uses graph data to instantiate question templates with real entity names + computed ground truth.

Templates:
```
B: "Which actors have worked with both {person_A} and {person_B}?"
   ground_truth = shared actors found by graph query

B: "How is {entity_A} connected to {entity_B}?"
   ground_truth = shortest path description

E: "List {person}'s films in chronological order in the corpus."
   ground_truth = list from graph

F: "Compare the typical collaborators of {director_A} and {director_B}."
   ground_truth = co-actor lists from graph
```

If graph is unavailable (test env), returns a fixed small set.

---

### Task 8 — Tests

- `tests/eval/test_judge.py` — judge parses scores correctly; handles malformed LLM output
- `tests/eval/test_runner.py` — runner calls both pipelines, persists results
- `tests/eval/test_scorecard.py` — scorecard computes category metrics correctly
- `tests/eval/test_fixtures.py` — all 25 questions have required fields
- `tests/adapters/persistence/test_sqlite_eval.py` — save + load eval results

---

## Acceptance criteria

- [ ] `pytest tests/ --ignore=tests/ingestion/test_communities.py` passes (≥ 180 tests)
- [ ] `scripts/run_eval.py --help` runs without error
- [ ] `scripts/run_eval.py --dry-run --limit 3` runs 3 questions through FakeLLM, prints scorecard
- [ ] All 25 fixed questions have non-empty question text, valid category, valid expected_mode
- [ ] LLM judge parses 1-5 scores correctly and normalises to 0-1
- [ ] EvalResults persisted to SQLite and re-loadable
