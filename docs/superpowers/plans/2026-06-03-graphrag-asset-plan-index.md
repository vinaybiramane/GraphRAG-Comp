# GraphRAG Asset — Plan Index

Spec: `docs/superpowers/specs/2026-06-03-graphrag-movie-asset-design.md`

This asset is delivered as a **sequence of plans**, each producing working, testable
software on its own. Later plans are written only after their predecessor lands, so
they are grounded in the interfaces that actually exist (not guesses).

| # | Plan | Status | File |
|---|------|--------|------|
| 1 | Foundation & Infrastructure | **Written** | `2026-06-03-graphrag-plan-01-foundation.md` |
| 2 | Ingestion Pipeline | Pending | (write after Plan 1 lands) |
| 3 | Graph Construction | Pending | (write after Plan 2 lands) |
| 4 | Retrieval Pipelines (GraphRAG + Traditional) | Pending | (write after Plan 3 lands) |
| 5 | Evaluation Framework | Pending | (write after Plan 4 lands) |
| 6 | API Layer | Pending | (write after Plan 5 lands) |
| 7 | Frontend (React SPA) | Pending | (write after Plan 6 lands) |

## Dependency notes carried forward (resolve in later plans)

- Cross-encoder re-ranker choice (optional in baseline) — Plan 4.
- Exact provenance JSON schema — finalized in Plan 4, consumed by Plan 6/7 contract tests.
- Graph visualization library final pick — Plan 7.
- Exact franchise mix to reach ~200 films — Plan 2.
