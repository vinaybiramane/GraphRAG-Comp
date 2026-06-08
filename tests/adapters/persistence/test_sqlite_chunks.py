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
