# Plan 06 — API Layer

**Predecessor:** Plan 05 (Evaluation Framework) — merged to master
**Spec ref:** §7 (Serving & Demo Layer)

---

## Goal

Build a FastAPI application that exposes all retrieval and evaluation capabilities
over HTTP. The frontend (Plan 07) will consume this API.

Endpoints:

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Liveness check |
| POST | `/query` | Ask a question → answer + provenance |
| GET | `/query/explain-route` | Debug routing decision |
| GET | `/eval/runs` | List past evaluation run IDs |
| POST | `/eval/runs` | Trigger a new evaluation run |
| GET | `/eval/runs/{run_id}` | All EvalResults for a run |
| GET | `/eval/runs/{run_id}/scorecard` | Rendered scorecard text |

---

## Architecture

```
src/graphrag_compare/api/
    __init__.py
    app.py          ← FastAPI factory + lifespan (Container lifecycle)
    deps.py         ← FastAPI Depends wiring (Container → port implementations)
    schemas.py      ← HTTP request/response Pydantic models (API contract)
    routes/
        __init__.py
        health.py
        query.py
        eval.py
```

**Key design choices:**

1. **App factory pattern** — `create_app(settings)` returns a configured FastAPI
   instance. Tests import the factory with fake settings; production uses real settings.

2. **Lifespan** (not startup/shutdown events) — Container is built once in `@asynccontextmanager
   lifespan`, stored on `app.state`, torn down on exit. This is the FastAPI-recommended pattern
   since 0.95+.

3. **`asyncio.to_thread`** for sync pipeline calls — all three pipelines are synchronous
   (Neo4j driver, SQLite, blocking LLM). We wrap them in `to_thread` so the FastAPI event
   loop isn't blocked.

4. **No streaming** — answers are <2000 tokens. JSON response is fine.

5. **Container-level caching** — Container is built once per process. Pipeline instances
   are singletons (expensive to construct due to model loading).

---

## Tasks

### Task 1 — API schemas (`api/schemas.py`)

Request/response Pydantic models that form the HTTP contract.
Independent of internal models — we don't expose internal implementation details.

### Task 2 — App factory + lifespan (`api/app.py`)

Build Container on startup, store on `app.state`, tear down on shutdown.
Register all routers.

### Task 3 — Dependency injection (`api/deps.py`)

FastAPI `Depends` functions that extract pipelines and repos from `request.app.state`.

### Task 4 — Routes: health, query, eval

All three route modules.

### Task 5 — Tests

`tests/api/` — using FastAPI's `TestClient` (sync) for all tests.
No mocking of HTTP layer needed — TestClient runs the full ASGI stack.

---

## Acceptance criteria

- [ ] `pytest tests/api/ -v` passes (≥ 30 tests)
- [ ] `python -m uvicorn graphrag_compare.api.app:app --reload` starts without error
- [ ] `curl http://localhost:8000/health` returns `{"status": "ok"}`
- [ ] `POST /query` with `{"question": "Who directed Inception?"}` returns an answer
- [ ] `GET /eval/runs` returns `[]` on a fresh DB
- [ ] `GET /eval/runs/{run_id}/scorecard` returns 404 for unknown run_id
