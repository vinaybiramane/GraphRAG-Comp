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
