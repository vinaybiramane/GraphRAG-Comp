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
