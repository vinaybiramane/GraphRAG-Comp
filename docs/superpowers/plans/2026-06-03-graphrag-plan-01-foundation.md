# Plan 1 — Foundation & Infrastructure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stand up the clean-architecture skeleton, config, domain models, provider/repository **ports** with fakes and a working **SQLite** implementation, plus a docker-compose stack (Neo4j + Milvus) — the foundation every later pipeline plugs into.

**Architecture:** Hexagonal / ports-and-adapters. A provider-agnostic `core` package defines domain models and `Protocol` interfaces (ports). Adapters implement those ports (fakes for tests, SQLite for persistence). A composition root wires concrete adapters from config. No infra detail leaks into `core`.

**Tech Stack:** Python 3.11+, Pydantic v2 + pydantic-settings, stdlib `sqlite3`, pytest, docker-compose (Neo4j Community, Milvus standalone).

---

## File Structure

```
pyproject.toml                         # deps + pytest config
.env.example                           # config template
docker-compose.yml                     # neo4j + milvus (+ etcd, minio)
README.md                              # how to run the stack
src/graphrag_compare/
  __init__.py
  config.py                            # Pydantic Settings
  container.py                         # composition root (wires adapters)
  core/
    __init__.py
    models.py                          # domain models (Document, Chunk, ...)
    ports/
      __init__.py
      llm.py                           # LLMProvider protocol + types
      embeddings.py                    # EmbeddingProvider protocol
      repositories.py                  # repository interfaces
  adapters/
    __init__.py
    llm/
      __init__.py
      fake.py                          # deterministic fake LLM
    embeddings/
      __init__.py
      fake.py                          # deterministic fake embeddings
    persistence/
      __init__.py
      sqlite/
        __init__.py
        connection.py                  # connect + schema bootstrap
        documents.py                   # SQLiteDocumentRepository
        chunks.py                      # SQLiteChunkRepository
        ingestion_state.py             # SQLiteIngestionStateRepository
tests/
  conftest.py
  test_smoke.py
  core/test_models.py
  adapters/llm/test_fake_llm.py
  adapters/embeddings/test_fake_embeddings.py
  adapters/persistence/test_sqlite_documents.py
  adapters/persistence/test_sqlite_chunks.py
  adapters/persistence/test_sqlite_ingestion_state.py
  test_container.py
  test_config.py
```

---

## Task 1: Project scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `src/graphrag_compare/__init__.py`
- Create: `tests/__init__.py`
- Test: `tests/test_smoke.py`

- [ ] **Step 1: Write the failing test**

`tests/test_smoke.py`:
```python
import graphrag_compare


def test_package_importable():
    assert graphrag_compare.__version__ == "0.1.0"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_smoke.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'graphrag_compare'`

- [ ] **Step 3: Create the package and config**

`pyproject.toml`:
```toml
[project]
name = "graphrag-compare"
version = "0.1.0"
description = "GraphRAG vs Traditional RAG comparison asset (movie domain)"
requires-python = ">=3.11"
dependencies = [
    "pydantic>=2.6",
    "pydantic-settings>=2.2",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.23",
]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
asyncio_mode = "auto"
```

`src/graphrag_compare/__init__.py`:
```python
__version__ = "0.1.0"
```

`tests/__init__.py`:
```python
```

- [ ] **Step 4: Install dev deps and run the test**

Run: `pip install -e ".[dev]"` then `pytest tests/test_smoke.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/graphrag_compare/__init__.py tests/__init__.py tests/test_smoke.py
git commit -m "chore: scaffold graphrag-compare package"
```

---

## Task 2: Configuration (Pydantic Settings)

**Files:**
- Create: `src/graphrag_compare/config.py`
- Create: `.env.example`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

`tests/test_config.py`:
```python
from graphrag_compare.config import Settings


def test_defaults_are_local_and_safe():
    s = Settings(_env_file=None)
    assert s.llm_provider == "fake"
    assert s.embedding_provider == "fake"
    assert s.sqlite_path.endswith(".db")
    assert s.neo4j_uri.startswith("bolt://")
    assert s.milvus_host == "localhost"


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("GRC_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("GRC_NEO4J_URI", "bolt://db:7687")
    s = Settings(_env_file=None)
    assert s.llm_provider == "anthropic"
    assert s.neo4j_uri == "bolt://db:7687"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'graphrag_compare.config'`

- [ ] **Step 3: Implement config**

`src/graphrag_compare/config.py`:
```python
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GRC_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Providers: "fake" keeps tests/POC offline and free.
    llm_provider: str = "fake"
    embedding_provider: str = "fake"

    # Anthropic (only used when llm_provider == "anthropic")
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-5"

    # Embeddings
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024

    # Stores
    sqlite_path: str = "data/graphrag_compare.db"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "graphrag123"
    milvus_host: str = "localhost"
    milvus_port: int = 19530

    # Raw document storage
    raw_docs_dir: str = "data/raw"
```

`.env.example`:
```dotenv
# Copy to .env and adjust. All keys are prefixed GRC_.
GRC_LLM_PROVIDER=fake
GRC_EMBEDDING_PROVIDER=fake
GRC_ANTHROPIC_API_KEY=
GRC_ANTHROPIC_MODEL=claude-sonnet-4-5
GRC_EMBEDDING_MODEL=BAAI/bge-m3
GRC_EMBEDDING_DIM=1024
GRC_SQLITE_PATH=data/graphrag_compare.db
GRC_NEO4J_URI=bolt://localhost:7687
GRC_NEO4J_USER=neo4j
GRC_NEO4J_PASSWORD=graphrag123
GRC_MILVUS_HOST=localhost
GRC_MILVUS_PORT=19530
GRC_RAW_DOCS_DIR=data/raw
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add src/graphrag_compare/config.py .env.example tests/test_config.py
git commit -m "feat: env-driven Settings with safe local defaults"
```

---

## Task 3: Domain models

**Files:**
- Create: `src/graphrag_compare/core/__init__.py`
- Create: `src/graphrag_compare/core/models.py`
- Test: `tests/core/test_models.py`, `tests/core/__init__.py`

- [ ] **Step 1: Write the failing test**

`tests/core/__init__.py`:
```python
```

`tests/core/test_models.py`:
```python
from graphrag_compare.core.models import (
    Chunk,
    Community,
    Document,
    Entity,
    Provenance,
    Relationship,
)


def test_document_requires_core_fields():
    doc = Document(
        doc_id="movie:inception",
        title="Inception",
        source="wikipedia",
        source_ref="https://en.wikipedia.org/wiki/Inception",
        raw_text="Inception is a 2010 film directed by Christopher Nolan.",
    )
    assert doc.doc_id == "movie:inception"
    assert doc.metadata == {}


def test_chunk_carries_provenance_range():
    chunk = Chunk(
        chunk_id="movie:inception::0",
        doc_id="movie:inception",
        text="Inception is a 2010 film.",
        section="Lead",
        char_start=0,
        char_end=25,
        ordinal=0,
    )
    assert chunk.char_end > chunk.char_start
    assert chunk.ordinal == 0


def test_entity_and_relationship_and_community():
    e = Entity(entity_id="person:nolan", name="Christopher Nolan", type="Person")
    r = Relationship(
        source_id="person:nolan",
        target_id="movie:inception",
        type="DIRECTED",
        evidence_chunk_ids=["movie:inception::0"],
    )
    c = Community(community_id="c1", level=0, member_entity_ids=["person:nolan"], summary="")
    assert e.type == "Person"
    assert r.type == "DIRECTED"
    assert c.level == 0


def test_provenance_defaults_empty():
    p = Provenance()
    assert p.entity_ids == []
    assert p.relationship_ids == []
    assert p.chunk_ids == []
    assert p.community_ids == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/core/test_models.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'graphrag_compare.core'`

- [ ] **Step 3: Implement models**

`src/graphrag_compare/core/__init__.py`:
```python
```

`src/graphrag_compare/core/models.py`:
```python
from __future__ import annotations

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A raw source document (e.g., a Wikipedia article) before chunking."""

    doc_id: str
    title: str
    source: str  # e.g. "wikipedia"
    source_ref: str  # URL or page id
    raw_text: str
    metadata: dict = Field(default_factory=dict)


class Chunk(BaseModel):
    """A structure-aware slice of a Document, with full provenance back to source."""

    chunk_id: str
    doc_id: str
    text: str
    section: str | None = None
    char_start: int
    char_end: int
    ordinal: int


class Entity(BaseModel):
    """A node in the knowledge graph (e.g., a Person or Movie)."""

    entity_id: str
    name: str
    type: str  # Person | Movie | Studio | Genre | Character | Award
    attributes: dict = Field(default_factory=dict)


class Relationship(BaseModel):
    """A directed edge between two entities, with evidence back to chunks."""

    source_id: str
    target_id: str
    type: str  # ACTED_IN | DIRECTED | WROTE | PRODUCED | ...
    evidence_chunk_ids: list[str] = Field(default_factory=list)
    attributes: dict = Field(default_factory=dict)


class Community(BaseModel):
    """A detected cluster of entities plus its LLM-generated summary."""

    community_id: str
    level: int
    member_entity_ids: list[str] = Field(default_factory=list)
    summary: str = ""


class Provenance(BaseModel):
    """What a query answer was grounded in. First-class, auditable output."""

    entity_ids: list[str] = Field(default_factory=list)
    relationship_ids: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    community_ids: list[str] = Field(default_factory=list)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/core/test_models.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/graphrag_compare/core/__init__.py src/graphrag_compare/core/models.py tests/core/
git commit -m "feat: core domain models (Document, Chunk, Entity, Relationship, Community, Provenance)"
```

---

## Task 4: LLM port + fake adapter

**Files:**
- Create: `src/graphrag_compare/core/ports/__init__.py`
- Create: `src/graphrag_compare/core/ports/llm.py`
- Create: `src/graphrag_compare/adapters/__init__.py`
- Create: `src/graphrag_compare/adapters/llm/__init__.py`
- Create: `src/graphrag_compare/adapters/llm/fake.py`
- Test: `tests/adapters/llm/test_fake_llm.py` (+ `__init__.py` files)

- [ ] **Step 1: Write the failing test**

`tests/adapters/__init__.py`, `tests/adapters/llm/__init__.py`: empty files.

`tests/adapters/llm/test_fake_llm.py`:
```python
from graphrag_compare.core.ports.llm import LLMMessage, LLMProvider
from graphrag_compare.adapters.llm.fake import FakeLLM


def test_fake_llm_satisfies_port():
    llm: LLMProvider = FakeLLM()
    resp = llm.complete([LLMMessage(role="user", content="hello")])
    assert isinstance(resp.text, str)
    assert resp.input_tokens > 0
    assert resp.output_tokens > 0
    assert resp.model == "fake"


def test_fake_llm_is_deterministic():
    llm = FakeLLM()
    msgs = [LLMMessage(role="user", content="same input")]
    assert llm.complete(msgs).text == llm.complete(msgs).text


def test_fake_llm_can_be_scripted():
    llm = FakeLLM(responses=["first", "second"])
    msgs = [LLMMessage(role="user", content="x")]
    assert llm.complete(msgs).text == "first"
    assert llm.complete(msgs).text == "second"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/adapters/llm/test_fake_llm.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'graphrag_compare.core.ports'`

- [ ] **Step 3: Implement the port and fake**

`src/graphrag_compare/core/ports/__init__.py`: empty file.

`src/graphrag_compare/core/ports/llm.py`:
```python
from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel


class LLMMessage(BaseModel):
    role: str  # "system" | "user" | "assistant"
    content: str


class LLMResponse(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    model: str


@runtime_checkable
class LLMProvider(Protocol):
    """Port for any LLM backend. Implementations live in adapters/llm/."""

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse: ...
```

`src/graphrag_compare/adapters/__init__.py`: empty file.
`src/graphrag_compare/adapters/llm/__init__.py`: empty file.

`src/graphrag_compare/adapters/llm/fake.py`:
```python
from __future__ import annotations

from graphrag_compare.core.ports.llm import LLMMessage, LLMResponse


def _count_tokens(text: str) -> int:
    # Cheap deterministic proxy: whitespace-ish word count, min 1.
    return max(1, len(text.split()))


class FakeLLM:
    """Deterministic, offline LLM for tests and POC default.

    If `responses` is provided, returns them in order (then repeats the last).
    Otherwise echoes a deterministic transformation of the last user message.
    """

    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses = list(responses) if responses else None
        self._idx = 0

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        last_user = next(
            (m.content for m in reversed(messages) if m.role == "user"), ""
        )
        if self._responses is not None:
            i = min(self._idx, len(self._responses) - 1)
            text = self._responses[i]
            self._idx += 1
        else:
            text = f"FAKE_ANSWER: {last_user}"
        prompt_tokens = sum(_count_tokens(m.content) for m in messages)
        return LLMResponse(
            text=text,
            input_tokens=prompt_tokens,
            output_tokens=_count_tokens(text),
            model="fake",
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/adapters/llm/test_fake_llm.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add src/graphrag_compare/core/ports/ src/graphrag_compare/adapters/__init__.py src/graphrag_compare/adapters/llm/ tests/adapters/
git commit -m "feat: LLMProvider port + deterministic FakeLLM"
```

---

## Task 5: Embedding port + fake adapter

**Files:**
- Create: `src/graphrag_compare/core/ports/embeddings.py`
- Create: `src/graphrag_compare/adapters/embeddings/__init__.py`
- Create: `src/graphrag_compare/adapters/embeddings/fake.py`
- Test: `tests/adapters/embeddings/test_fake_embeddings.py` (+ `__init__.py`)

- [ ] **Step 1: Write the failing test**

`tests/adapters/embeddings/__init__.py`: empty file.

`tests/adapters/embeddings/test_fake_embeddings.py`:
```python
import math

from graphrag_compare.core.ports.embeddings import EmbeddingProvider
from graphrag_compare.adapters.embeddings.fake import FakeEmbedder


def test_fake_embedder_satisfies_port_and_dim():
    emb: EmbeddingProvider = FakeEmbedder(dimension=8)
    vectors = emb.embed(["hello", "world"])
    assert emb.dimension == 8
    assert len(vectors) == 2
    assert all(len(v) == 8 for v in vectors)


def test_fake_embedder_is_deterministic_and_normalized():
    emb = FakeEmbedder(dimension=16)
    v1 = emb.embed(["inception"])[0]
    v2 = emb.embed(["inception"])[0]
    assert v1 == v2
    norm = math.sqrt(sum(x * x for x in v1))
    assert abs(norm - 1.0) < 1e-6


def test_different_text_gives_different_vector():
    emb = FakeEmbedder(dimension=16)
    assert emb.embed(["nolan"])[0] != emb.embed(["tarantino"])[0]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/adapters/embeddings/test_fake_embeddings.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'graphrag_compare.core.ports.embeddings'`

- [ ] **Step 3: Implement the port and fake**

`src/graphrag_compare/core/ports/embeddings.py`:
```python
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Port for any embedding backend. Implementations live in adapters/embeddings/."""

    @property
    def dimension(self) -> int: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...
```

`src/graphrag_compare/adapters/embeddings/__init__.py`: empty file.

`src/graphrag_compare/adapters/embeddings/fake.py`:
```python
from __future__ import annotations

import hashlib
import math


class FakeEmbedder:
    """Deterministic, offline embeddings for tests and POC default.

    Produces L2-normalized vectors derived from a hash of the input text, so the
    same text always maps to the same vector and different texts differ.
    """

    def __init__(self, dimension: int = 1024) -> None:
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    def _one(self, text: str) -> list[float]:
        values: list[float] = []
        counter = 0
        while len(values) < self._dim:
            digest = hashlib.sha256(f"{text}:{counter}".encode()).digest()
            for byte in digest:
                values.append((byte / 255.0) * 2.0 - 1.0)  # in [-1, 1]
                if len(values) == self._dim:
                    break
            counter += 1
        norm = math.sqrt(sum(v * v for v in values)) or 1.0
        return [v / norm for v in values]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/adapters/embeddings/test_fake_embeddings.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add src/graphrag_compare/core/ports/embeddings.py src/graphrag_compare/adapters/embeddings/ tests/adapters/embeddings/
git commit -m "feat: EmbeddingProvider port + deterministic FakeEmbedder"
```

---

## Task 6: Repository ports

**Files:**
- Create: `src/graphrag_compare/core/ports/repositories.py`
- Test: covered indirectly by Tasks 8–10; add a structural test here.
- Test: `tests/core/test_repository_ports.py`

- [ ] **Step 1: Write the failing test**

`tests/core/test_repository_ports.py`:
```python
from graphrag_compare.core.ports.repositories import (
    ChunkRepository,
    DocumentRepository,
    IngestionStateRepository,
)


def test_ports_are_protocols_with_expected_methods():
    assert hasattr(DocumentRepository, "upsert")
    assert hasattr(DocumentRepository, "get")
    assert hasattr(DocumentRepository, "list_ids")
    assert hasattr(ChunkRepository, "add_many")
    assert hasattr(ChunkRepository, "get_by_doc")
    assert hasattr(IngestionStateRepository, "set_state")
    assert hasattr(IngestionStateRepository, "get_state")
    assert hasattr(IngestionStateRepository, "is_done")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/core/test_repository_ports.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'graphrag_compare.core.ports.repositories'`

- [ ] **Step 3: Implement the ports**

`src/graphrag_compare/core/ports/repositories.py`:
```python
from __future__ import annotations

from typing import Protocol, runtime_checkable

from graphrag_compare.core.models import Chunk, Document


@runtime_checkable
class DocumentRepository(Protocol):
    def upsert(self, document: Document) -> None:
        """Insert or replace a document by doc_id (idempotent)."""
        ...

    def get(self, doc_id: str) -> Document | None: ...

    def list_ids(self) -> list[str]: ...


@runtime_checkable
class ChunkRepository(Protocol):
    def add_many(self, chunks: list[Chunk]) -> None:
        """Insert chunks; replacing any existing chunk with the same chunk_id."""
        ...

    def get_by_doc(self, doc_id: str) -> list[Chunk]: ...

    def get(self, chunk_id: str) -> Chunk | None: ...


@runtime_checkable
class IngestionStateRepository(Protocol):
    """Tracks per-document, per-stage progress so ingestion is resumable."""

    def set_state(self, doc_id: str, stage: str, status: str) -> None: ...

    def get_state(self, doc_id: str, stage: str) -> str | None: ...

    def is_done(self, doc_id: str, stage: str) -> bool: ...
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/core/test_repository_ports.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/graphrag_compare/core/ports/repositories.py tests/core/test_repository_ports.py
git commit -m "feat: repository ports (Document, Chunk, IngestionState)"
```

---

## Task 7: SQLite connection + schema bootstrap

**Files:**
- Create: `src/graphrag_compare/adapters/persistence/__init__.py`
- Create: `src/graphrag_compare/adapters/persistence/sqlite/__init__.py`
- Create: `src/graphrag_compare/adapters/persistence/sqlite/connection.py`
- Test: `tests/adapters/persistence/test_sqlite_connection.py` (+ `__init__.py`)

- [ ] **Step 1: Write the failing test**

`tests/adapters/persistence/__init__.py`: empty file.

`tests/adapters/persistence/test_sqlite_connection.py`:
```python
from graphrag_compare.adapters.persistence.sqlite.connection import connect


def test_connect_creates_schema(tmp_path):
    db = tmp_path / "t.db"
    conn = connect(str(db))
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    assert {"documents", "chunks", "ingestion_state"} <= tables
    conn.close()


def test_connect_is_idempotent(tmp_path):
    db = tmp_path / "t.db"
    connect(str(db)).close()
    # Second connect must not raise on existing tables.
    connect(str(db)).close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/adapters/persistence/test_sqlite_connection.py -v`
Expected: FAIL — `ModuleNotFoundError` for the connection module.

- [ ] **Step 3: Implement connection + schema**

`src/graphrag_compare/adapters/persistence/__init__.py`: empty file.
`src/graphrag_compare/adapters/persistence/sqlite/__init__.py`: empty file.

`src/graphrag_compare/adapters/persistence/sqlite/connection.py`:
```python
from __future__ import annotations

import os
import sqlite3

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id     TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    source     TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    raw_text   TEXT NOT NULL,
    metadata   TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id   TEXT PRIMARY KEY,
    doc_id     TEXT NOT NULL,
    text       TEXT NOT NULL,
    section    TEXT,
    char_start INTEGER NOT NULL,
    char_end   INTEGER NOT NULL,
    ordinal    INTEGER NOT NULL,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);

CREATE TABLE IF NOT EXISTS ingestion_state (
    doc_id  TEXT NOT NULL,
    stage   TEXT NOT NULL,
    status  TEXT NOT NULL,
    PRIMARY KEY (doc_id, stage)
);
"""


def connect(sqlite_path: str) -> sqlite3.Connection:
    """Open a SQLite connection, creating parent dirs and schema if needed."""
    parent = os.path.dirname(sqlite_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(sqlite_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(_SCHEMA)
    conn.commit()
    return conn
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/adapters/persistence/test_sqlite_connection.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add src/graphrag_compare/adapters/persistence/ tests/adapters/persistence/__init__.py tests/adapters/persistence/test_sqlite_connection.py
git commit -m "feat: SQLite connection + schema bootstrap"
```

---

## Task 8: SQLite DocumentRepository

**Files:**
- Create: `src/graphrag_compare/adapters/persistence/sqlite/documents.py`
- Test: `tests/adapters/persistence/test_sqlite_documents.py`

- [ ] **Step 1: Write the failing test**

`tests/adapters/persistence/test_sqlite_documents.py`:
```python
import pytest

from graphrag_compare.core.models import Document
from graphrag_compare.core.ports.repositories import DocumentRepository
from graphrag_compare.adapters.persistence.sqlite.connection import connect
from graphrag_compare.adapters.persistence.sqlite.documents import (
    SQLiteDocumentRepository,
)


@pytest.fixture
def repo(tmp_path):
    conn = connect(str(tmp_path / "t.db"))
    yield SQLiteDocumentRepository(conn)
    conn.close()


def _doc(doc_id="movie:inception", title="Inception"):
    return Document(
        doc_id=doc_id,
        title=title,
        source="wikipedia",
        source_ref="https://en.wikipedia.org/wiki/Inception",
        raw_text="Directed by Christopher Nolan.",
        metadata={"year": 2010},
    )


def test_satisfies_port(repo):
    assert isinstance(repo, DocumentRepository)


def test_upsert_then_get_roundtrip(repo):
    repo.upsert(_doc())
    got = repo.get("movie:inception")
    assert got is not None
    assert got.title == "Inception"
    assert got.metadata == {"year": 2010}


def test_get_missing_returns_none(repo):
    assert repo.get("nope") is None


def test_upsert_is_idempotent_and_updates(repo):
    repo.upsert(_doc())
    repo.upsert(_doc(title="Inception (2010)"))
    assert repo.get("movie:inception").title == "Inception (2010)"
    assert repo.list_ids() == ["movie:inception"]


def test_list_ids(repo):
    repo.upsert(_doc("a", "A"))
    repo.upsert(_doc("b", "B"))
    assert set(repo.list_ids()) == {"a", "b"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/adapters/persistence/test_sqlite_documents.py -v`
Expected: FAIL — `ModuleNotFoundError` for the documents module.

- [ ] **Step 3: Implement the repository**

`src/graphrag_compare/adapters/persistence/sqlite/documents.py`:
```python
from __future__ import annotations

import json
import sqlite3

from graphrag_compare.core.models import Document


class SQLiteDocumentRepository:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def upsert(self, document: Document) -> None:
        self._conn.execute(
            """
            INSERT INTO documents (doc_id, title, source, source_ref, raw_text, metadata)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                title=excluded.title,
                source=excluded.source,
                source_ref=excluded.source_ref,
                raw_text=excluded.raw_text,
                metadata=excluded.metadata
            """,
            (
                document.doc_id,
                document.title,
                document.source,
                document.source_ref,
                document.raw_text,
                json.dumps(document.metadata),
            ),
        )
        self._conn.commit()

    def get(self, doc_id: str) -> Document | None:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            return None
        return Document(
            doc_id=row["doc_id"],
            title=row["title"],
            source=row["source"],
            source_ref=row["source_ref"],
            raw_text=row["raw_text"],
            metadata=json.loads(row["metadata"]),
        )

    def list_ids(self) -> list[str]:
        rows = self._conn.execute("SELECT doc_id FROM documents").fetchall()
        return [r["doc_id"] for r in rows]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/adapters/persistence/test_sqlite_documents.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add src/graphrag_compare/adapters/persistence/sqlite/documents.py tests/adapters/persistence/test_sqlite_documents.py
git commit -m "feat: SQLiteDocumentRepository with idempotent upsert"
```

---

## Task 9: SQLite ChunkRepository

**Files:**
- Create: `src/graphrag_compare/adapters/persistence/sqlite/chunks.py`
- Test: `tests/adapters/persistence/test_sqlite_chunks.py`

- [ ] **Step 1: Write the failing test**

`tests/adapters/persistence/test_sqlite_chunks.py`:
```python
import pytest

from graphrag_compare.core.models import Chunk, Document
from graphrag_compare.core.ports.repositories import ChunkRepository
from graphrag_compare.adapters.persistence.sqlite.connection import connect
from graphrag_compare.adapters.persistence.sqlite.chunks import SQLiteChunkRepository
from graphrag_compare.adapters.persistence.sqlite.documents import (
    SQLiteDocumentRepository,
)


@pytest.fixture
def conn(tmp_path):
    c = connect(str(tmp_path / "t.db"))
    # A parent document must exist for the FK.
    SQLiteDocumentRepository(c).upsert(
        Document(
            doc_id="movie:inception",
            title="Inception",
            source="wikipedia",
            source_ref="x",
            raw_text="x",
        )
    )
    yield c
    c.close()


def _chunk(ordinal: int) -> Chunk:
    return Chunk(
        chunk_id=f"movie:inception::{ordinal}",
        doc_id="movie:inception",
        text=f"chunk {ordinal}",
        section="Lead",
        char_start=ordinal * 10,
        char_end=ordinal * 10 + 9,
        ordinal=ordinal,
    )


def test_satisfies_port(conn):
    assert isinstance(SQLiteChunkRepository(conn), ChunkRepository)


def test_add_many_then_get_by_doc_ordered(conn):
    repo = SQLiteChunkRepository(conn)
    repo.add_many([_chunk(1), _chunk(0)])
    chunks = repo.get_by_doc("movie:inception")
    assert [c.ordinal for c in chunks] == [0, 1]  # returned in ordinal order


def test_get_single_chunk(conn):
    repo = SQLiteChunkRepository(conn)
    repo.add_many([_chunk(0)])
    got = repo.get("movie:inception::0")
    assert got is not None and got.char_end == 9


def test_add_many_replaces_existing_chunk_id(conn):
    repo = SQLiteChunkRepository(conn)
    repo.add_many([_chunk(0)])
    repo.add_many([_chunk(0)])  # same chunk_id, must not duplicate or raise
    assert len(repo.get_by_doc("movie:inception")) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/adapters/persistence/test_sqlite_chunks.py -v`
Expected: FAIL — `ModuleNotFoundError` for the chunks module.

- [ ] **Step 3: Implement the repository**

`src/graphrag_compare/adapters/persistence/sqlite/chunks.py`:
```python
from __future__ import annotations

import sqlite3

from graphrag_compare.core.models import Chunk


class SQLiteChunkRepository:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def add_many(self, chunks: list[Chunk]) -> None:
        self._conn.executemany(
            """
            INSERT INTO chunks
                (chunk_id, doc_id, text, section, char_start, char_end, ordinal)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(chunk_id) DO UPDATE SET
                doc_id=excluded.doc_id,
                text=excluded.text,
                section=excluded.section,
                char_start=excluded.char_start,
                char_end=excluded.char_end,
                ordinal=excluded.ordinal
            """,
            [
                (
                    c.chunk_id,
                    c.doc_id,
                    c.text,
                    c.section,
                    c.char_start,
                    c.char_end,
                    c.ordinal,
                )
                for c in chunks
            ],
        )
        self._conn.commit()

    def _row_to_chunk(self, row: sqlite3.Row) -> Chunk:
        return Chunk(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            text=row["text"],
            section=row["section"],
            char_start=row["char_start"],
            char_end=row["char_end"],
            ordinal=row["ordinal"],
        )

    def get_by_doc(self, doc_id: str) -> list[Chunk]:
        rows = self._conn.execute(
            "SELECT * FROM chunks WHERE doc_id = ? ORDER BY ordinal", (doc_id,)
        ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def get(self, chunk_id: str) -> Chunk | None:
        row = self._conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        return self._row_to_chunk(row) if row else None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/adapters/persistence/test_sqlite_chunks.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/graphrag_compare/adapters/persistence/sqlite/chunks.py tests/adapters/persistence/test_sqlite_chunks.py
git commit -m "feat: SQLiteChunkRepository (ordered, idempotent)"
```

---

## Task 10: SQLite IngestionStateRepository (resumable)

**Files:**
- Create: `src/graphrag_compare/adapters/persistence/sqlite/ingestion_state.py`
- Test: `tests/adapters/persistence/test_sqlite_ingestion_state.py`

- [ ] **Step 1: Write the failing test**

`tests/adapters/persistence/test_sqlite_ingestion_state.py`:
```python
import pytest

from graphrag_compare.core.ports.repositories import IngestionStateRepository
from graphrag_compare.adapters.persistence.sqlite.connection import connect
from graphrag_compare.adapters.persistence.sqlite.ingestion_state import (
    SQLiteIngestionStateRepository,
)


@pytest.fixture
def repo(tmp_path):
    conn = connect(str(tmp_path / "t.db"))
    yield SQLiteIngestionStateRepository(conn)
    conn.close()


def test_satisfies_port(repo):
    assert isinstance(repo, IngestionStateRepository)


def test_unset_state_is_none_and_not_done(repo):
    assert repo.get_state("d1", "embed") is None
    assert repo.is_done("d1", "embed") is False


def test_set_then_get(repo):
    repo.set_state("d1", "embed", "done")
    assert repo.get_state("d1", "embed") == "done"
    assert repo.is_done("d1", "embed") is True


def test_set_overwrites_same_stage(repo):
    repo.set_state("d1", "embed", "in_progress")
    repo.set_state("d1", "embed", "done")
    assert repo.get_state("d1", "embed") == "done"


def test_is_done_only_for_done_status(repo):
    repo.set_state("d1", "extract", "failed")
    assert repo.is_done("d1", "extract") is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/adapters/persistence/test_sqlite_ingestion_state.py -v`
Expected: FAIL — `ModuleNotFoundError` for the ingestion_state module.

- [ ] **Step 3: Implement the repository**

`src/graphrag_compare/adapters/persistence/sqlite/ingestion_state.py`:
```python
from __future__ import annotations

import sqlite3

_DONE = "done"


class SQLiteIngestionStateRepository:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def set_state(self, doc_id: str, stage: str, status: str) -> None:
        self._conn.execute(
            """
            INSERT INTO ingestion_state (doc_id, stage, status)
            VALUES (?, ?, ?)
            ON CONFLICT(doc_id, stage) DO UPDATE SET status=excluded.status
            """,
            (doc_id, stage, status),
        )
        self._conn.commit()

    def get_state(self, doc_id: str, stage: str) -> str | None:
        row = self._conn.execute(
            "SELECT status FROM ingestion_state WHERE doc_id = ? AND stage = ?",
            (doc_id, stage),
        ).fetchone()
        return row["status"] if row else None

    def is_done(self, doc_id: str, stage: str) -> bool:
        return self.get_state(doc_id, stage) == _DONE
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/adapters/persistence/test_sqlite_ingestion_state.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add src/graphrag_compare/adapters/persistence/sqlite/ingestion_state.py tests/adapters/persistence/test_sqlite_ingestion_state.py
git commit -m "feat: SQLiteIngestionStateRepository for resumable ingestion"
```

---

## Task 11: Composition root (container)

**Files:**
- Create: `src/graphrag_compare/container.py`
- Test: `tests/test_container.py`

- [ ] **Step 1: Write the failing test**

`tests/test_container.py`:
```python
from graphrag_compare.config import Settings
from graphrag_compare.container import Container
from graphrag_compare.core.ports.embeddings import EmbeddingProvider
from graphrag_compare.core.ports.llm import LLMProvider
from graphrag_compare.core.ports.repositories import (
    ChunkRepository,
    DocumentRepository,
    IngestionStateRepository,
)


def test_container_wires_fakes_by_default(tmp_path):
    settings = Settings(
        _env_file=None,
        sqlite_path=str(tmp_path / "t.db"),
        embedding_dim=8,
    )
    c = Container(settings)
    assert isinstance(c.llm, LLMProvider)
    assert isinstance(c.embedder, EmbeddingProvider)
    assert c.embedder.dimension == 8
    assert isinstance(c.documents, DocumentRepository)
    assert isinstance(c.chunks, ChunkRepository)
    assert isinstance(c.ingestion_state, IngestionStateRepository)


def test_container_unknown_provider_raises(tmp_path):
    settings = Settings(
        _env_file=None,
        sqlite_path=str(tmp_path / "t.db"),
        llm_provider="does-not-exist",
    )
    try:
        Container(settings)
        assert False, "expected ValueError"
    except ValueError as e:
        assert "does-not-exist" in str(e)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_container.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'graphrag_compare.container'`

- [ ] **Step 3: Implement the container**

`src/graphrag_compare/container.py`:
```python
from __future__ import annotations

from graphrag_compare.config import Settings
from graphrag_compare.adapters.embeddings.fake import FakeEmbedder
from graphrag_compare.adapters.llm.fake import FakeLLM
from graphrag_compare.adapters.persistence.sqlite.chunks import SQLiteChunkRepository
from graphrag_compare.adapters.persistence.sqlite.connection import connect
from graphrag_compare.adapters.persistence.sqlite.documents import (
    SQLiteDocumentRepository,
)
from graphrag_compare.adapters.persistence.sqlite.ingestion_state import (
    SQLiteIngestionStateRepository,
)
from graphrag_compare.core.ports.embeddings import EmbeddingProvider
from graphrag_compare.core.ports.llm import LLMProvider


class Container:
    """Composition root. Builds concrete adapters from Settings.

    This is the ONLY place that knows which concrete implementation backs each
    port. Swapping providers/stores happens here, driven by config.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.llm: LLMProvider = self._build_llm(settings)
        self.embedder: EmbeddingProvider = self._build_embedder(settings)

        conn = connect(settings.sqlite_path)
        self._conn = conn
        self.documents = SQLiteDocumentRepository(conn)
        self.chunks = SQLiteChunkRepository(conn)
        self.ingestion_state = SQLiteIngestionStateRepository(conn)

    @staticmethod
    def _build_llm(settings: Settings) -> LLMProvider:
        if settings.llm_provider == "fake":
            return FakeLLM()
        # Real providers (e.g., "anthropic") are added in a later plan.
        raise ValueError(f"Unknown llm_provider: {settings.llm_provider}")

    @staticmethod
    def _build_embedder(settings: Settings) -> EmbeddingProvider:
        if settings.embedding_provider == "fake":
            return FakeEmbedder(dimension=settings.embedding_dim)
        raise ValueError(
            f"Unknown embedding_provider: {settings.embedding_provider}"
        )

    def close(self) -> None:
        self._conn.close()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_container.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add src/graphrag_compare/container.py tests/test_container.py
git commit -m "feat: composition root wiring fakes + SQLite from config"
```

---

## Task 12: docker-compose (Neo4j + Milvus) + run docs

**Files:**
- Create: `docker-compose.yml`
- Create: `README.md`
- Create: `.gitignore`
- Test: manual (infra) — documented verification steps below.

- [ ] **Step 1: Write the compose stack**

`docker-compose.yml`:
```yaml
services:
  neo4j:
    image: neo4j:5.20-community
    ports:
      - "7474:7474"   # browser UI
      - "7687:7687"   # bolt
    environment:
      NEO4J_AUTH: neo4j/graphrag123
      NEO4J_PLUGINS: '["apoc"]'
    healthcheck:
      test: ["CMD", "wget", "-qO-", "http://localhost:7474"]
      interval: 10s
      timeout: 5s
      retries: 10
    volumes:
      - neo4j_data:/data

  etcd:
    image: quay.io/coreos/etcd:v3.5.5
    environment:
      - ETCD_AUTO_COMPACTION_MODE=revision
      - ETCD_AUTO_COMPACTION_RETENTION=1000
      - ETCD_QUOTA_BACKEND_BYTES=4294967296
    command: etcd -advertise-client-urls=http://127.0.0.1:2379 -listen-client-urls http://0.0.0.0:2379 --data-dir /etcd

  minio:
    image: minio/minio:RELEASE.2023-03-20T20-16-18Z
    environment:
      MINIO_ACCESS_KEY: minioadmin
      MINIO_SECRET_KEY: minioadmin
    command: minio server /minio_data
    volumes:
      - minio_data:/minio_data

  milvus:
    image: milvusdb/milvus:v2.4.4
    command: ["milvus", "run", "standalone"]
    environment:
      ETCD_ENDPOINTS: etcd:2379
      MINIO_ADDRESS: minio:9000
    ports:
      - "19530:19530"   # grpc
      - "9091:9091"     # metrics/health
    depends_on:
      - etcd
      - minio
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9091/healthz"]
      interval: 30s
      timeout: 20s
      retries: 5
    volumes:
      - milvus_data:/var/lib/milvus

volumes:
  neo4j_data:
  minio_data:
  milvus_data:
```

`.gitignore`:
```gitignore
__pycache__/
*.pyc
.pytest_cache/
*.egg-info/
.env
data/
.venv/
venv/
```

`README.md`:
```markdown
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
```

- [ ] **Step 2: Bring up the stack**

Run: `docker compose up -d`
Expected: `neo4j`, `etcd`, `minio`, `milvus` containers start.

- [ ] **Step 3: Verify Neo4j and Milvus health**

Run: `docker compose ps`
Expected: containers `running`; neo4j `healthy`.

Run: `curl http://localhost:9091/healthz`
Expected: `OK` (Milvus may take ~30–60s to report healthy).

- [ ] **Step 4: Verify full test suite is green**

Run: `pytest -v`
Expected: all tests from Tasks 1–11 PASS.

- [ ] **Step 5: Commit**

```bash
git add docker-compose.yml README.md .gitignore
git commit -m "chore: docker-compose (Neo4j + Milvus) + run docs"
```

---

## Self-Review

**Spec coverage (Plan 1 scope only):**
- §2 hexagonal architecture → Tasks 3–6 (core models + ports), Task 11 (composition root). ✓
- §2/§8 SQLite behind repository interface → Tasks 6–10. ✓
- §3 provider abstraction (LLM + embeddings) → Tasks 4–5. ✓
- §3 idempotent/resumable ingestion state → Task 10. ✓
- §3 chunk provenance fields (`char_start/end`, `section`, `ordinal`) → Task 3 (model) + Task 9 (persistence). ✓
- §8 config-driven, `.env` → Task 2. ✓
- §8 docker-compose (Neo4j + Milvus) → Task 12. ✓
- §9 tech stack (Python 3.11, Pydantic, pytest) → Task 1. ✓

Deferred to later plans (correctly out of scope here): real Anthropic LLM adapter
and real bge-m3 embedder (Plan 2), Neo4j/Milvus client adapters (Plans 2–3),
Entity/Relationship/Community persistence (Plan 3), API (Plan 6), frontend (Plan 7).
The `Entity`/`Relationship`/`Community` models are defined now (Task 3) to stabilize
the domain vocabulary, but their repositories come later.

**Placeholder scan:** No TBD/TODO; every code step contains complete, runnable code. ✓

**Type consistency:** `Settings` field names match `.env.example` and `Container`
usage; `Document`/`Chunk` fields are identical across model (Task 3), SQLite schema
(Task 7), and repositories (Tasks 8–9); port method names (`upsert`, `get`,
`list_ids`, `add_many`, `get_by_doc`, `set_state`, `get_state`, `is_done`) match
their SQLite implementations and the container's attributes. ✓
```
