# GraphRAG vs Traditional RAG — Movie Domain Asset

Enterprise-ready POC comparing GraphRAG with traditional vector RAG over a
movie-domain corpus. See `docs/superpowers/specs/` for the design and
`docs/superpowers/plans/` for implementation plans.

## Prerequisites
- Python 3.11+
- Docker + Docker Compose

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env
```

## Run the data stores
```bash
docker compose up -d
# Neo4j browser: http://localhost:7474  (neo4j / graphrag123)
# Milvus health: curl http://localhost:9091/healthz  -> "OK"
```

## Run the tests
```bash
pytest -v
```

## Architecture
Hexagonal: a provider-agnostic `core` (domain models + ports) with swappable
adapters (`fake` providers + SQLite for the POC). The composition root in
`src/graphrag_compare/container.py` wires concrete adapters from `.env`.
