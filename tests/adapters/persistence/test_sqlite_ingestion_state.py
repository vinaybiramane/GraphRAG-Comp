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
