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
