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

-- FTS5 virtual table for BM25 full-text search over chunk text.
--
-- Why a separate virtual table instead of querying chunks directly?
-- SQLite's built-in LIKE operator does not support BM25 scoring — it's a
-- simple O(n) scan with no relevance ranking. FTS5 builds an inverted index
-- at insert time and exposes bm25() for proper term-frequency scoring.
--
-- content='chunks' means FTS5 does NOT duplicate the text — it references the
-- real chunks table. The UNINDEXED marker on chunk_id means it's stored but
-- not indexed (we use it as a lookup key, not a search term).
--
-- The INSERT trigger keeps the FTS5 index in sync automatically whenever
-- chunks are added. The DELETE + UPDATE triggers handle re-ingestion.
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    text,
    content='chunks',
    content_rowid='rowid'
);

CREATE TRIGGER IF NOT EXISTS chunks_fts_ai
    AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, chunk_id, text)
    VALUES (new.rowid, new.chunk_id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_fts_ad
    AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, chunk_id, text)
    VALUES ('delete', old.rowid, old.chunk_id, old.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_fts_au
    AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, chunk_id, text)
    VALUES ('delete', old.rowid, old.chunk_id, old.text);
    INSERT INTO chunks_fts(rowid, chunk_id, text)
    VALUES (new.rowid, new.chunk_id, new.text);
END;

-- Evaluation results — one row per (run_id, pipeline, question_id) triple.
--
-- Why store ground_truth and context_chunks here?
-- The golden fixtures can evolve. Storing them at eval time creates a snapshot
-- so we can re-read old runs without needing the original fixtures file.
-- context_chunks is stored as a JSON array so we don't need a separate table.
CREATE TABLE IF NOT EXISTS eval_results (
    result_id       TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL,
    timestamp       TEXT NOT NULL,
    pipeline        TEXT NOT NULL,
    question_id     TEXT NOT NULL,
    category        TEXT NOT NULL,
    question        TEXT NOT NULL,
    answer          TEXT NOT NULL,
    faithfulness    REAL,
    relevance       REAL,
    entity_hit_rate REAL,
    latency_ms      REAL,
    tokens_used     INTEGER,
    ground_truth    TEXT,
    context_chunks  TEXT DEFAULT '[]'   -- JSON array of chunk strings
);

CREATE INDEX IF NOT EXISTS idx_eval_run      ON eval_results(run_id);
CREATE INDEX IF NOT EXISTS idx_eval_pipeline ON eval_results(pipeline, category);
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
