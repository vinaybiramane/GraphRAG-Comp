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

    def get_by_ids(self, chunk_ids: list[str]) -> list[Chunk]:
        """Bulk fetch chunks preserving the order of chunk_ids.

        Why not a single WHERE chunk_id IN (...)  with ORDER BY?
        SQL IN-list order is undefined — the database returns rows in whatever
        order it finds them. Retrieval pipelines pass chunk_ids in relevance-
        ranked order (best match first) and expect that order preserved in the
        returned list so they can truncate to top-k correctly.

        We use a dict for O(1) lookup and rebuild the list in original order.
        Missing chunk_ids are silently skipped (the chunk may have been deleted
        or the vector store references a stale id).
        """
        if not chunk_ids:
            return []
        placeholders = ",".join("?" * len(chunk_ids))
        rows = self._conn.execute(
            f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})",
            chunk_ids,
        ).fetchall()
        by_id = {r["chunk_id"]: self._row_to_chunk(r) for r in rows}
        return [by_id[cid] for cid in chunk_ids if cid in by_id]

    def search_bm25(self, query: str, top_k: int = 15) -> list[tuple[str, float]]:
        """BM25 full-text search over chunk text via SQLite FTS5.

        Why bm25(chunks_fts) returns negatives:
        SQLite's bm25() function returns negative values where more-negative
        means more relevant (rank -5.0 beats rank -1.0). We return the raw
        scores; RRF in the retrieval pipelines only uses rank position, not
        the score value itself, so the sign doesn't matter there.

        FTS5 query syntax: the query string is matched against the indexed text
        using BM25 weighting. Punctuation in query is stripped automatically.
        We wrap in a try/except because an empty or malformed query string
        (e.g. all stop-words) can cause FTS5 to raise a sqlite3.OperationalError.
        """
        if not query.strip():
            return []
        try:
            rows = self._conn.execute(
                """
                SELECT chunk_id, bm25(chunks_fts) AS score
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY score
                LIMIT ?
                """,
                (query, top_k),
            ).fetchall()
            return [(r["chunk_id"], r["score"]) for r in rows]
        except Exception:
            # FTS5 can raise OperationalError on certain query strings
            # (e.g. queries that are purely punctuation or stop words).
            # Gracefully degrade to empty — vector search still runs.
            return []
