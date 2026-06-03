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
