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
