"""Tests for SQLite FTS5 BM25 search and get_by_ids — Plan 04 additions."""

import sqlite3

import pytest

from graphrag_compare.adapters.persistence.sqlite.chunks import SQLiteChunkRepository
from graphrag_compare.adapters.persistence.sqlite.connection import connect
from graphrag_compare.core.models import Chunk


@pytest.fixture
def repo(tmp_path):
    """Fresh SQLite repo with a parent document row pre-inserted.

    Why insert a document first?
    The chunks table has FOREIGN KEY (doc_id) REFERENCES documents(doc_id).
    All test chunks use doc_id='d0', so we insert that document once here.
    """
    conn = connect(str(tmp_path / "test.db"))
    conn.execute(
        "INSERT OR IGNORE INTO documents (doc_id, title, source, source_ref, raw_text) "
        "VALUES ('d0', 'Test Doc', 'test', 'http://test', 'raw')"
    )
    conn.commit()
    return SQLiteChunkRepository(conn)


def _chunk(cid: str, text: str, ordinal: int = 0) -> Chunk:
    return Chunk(
        chunk_id=cid, doc_id="d0", text=text,
        char_start=0, char_end=len(text), ordinal=ordinal,
    )


class TestGetByIds:
    def test_returns_chunks_in_requested_order(self, repo):
        """get_by_ids must preserve the order of chunk_ids passed in."""
        repo.add_many([
            _chunk("c1", "First chunk"),
            _chunk("c2", "Second chunk"),
            _chunk("c3", "Third chunk"),
        ])
        # Request in reverse order
        result = repo.get_by_ids(["c3", "c1", "c2"])
        assert [c.chunk_id for c in result] == ["c3", "c1", "c2"]

    def test_missing_ids_silently_skipped(self, repo):
        repo.add_many([_chunk("c1", "text")])
        result = repo.get_by_ids(["c1", "c_does_not_exist"])
        assert len(result) == 1
        assert result[0].chunk_id == "c1"

    def test_empty_list_returns_empty(self, repo):
        result = repo.get_by_ids([])
        assert result == []

    def test_single_id(self, repo):
        repo.add_many([_chunk("c1", "Only chunk")])
        result = repo.get_by_ids(["c1"])
        assert len(result) == 1
        assert result[0].text == "Only chunk"


class TestSearchBM25:
    def test_relevant_chunk_scores_higher(self, repo):
        """A chunk containing the query term ranks above an unrelated chunk.

        Why 'Nolan directed' not 'Nolan director'?
        SQLite FTS5 uses exact token matching (no stemming by default).
        The chunk contains 'directed' (past tense), not 'director' (noun).
        Using the exact word form 'directed' ensures a genuine BM25 match.
        """
        repo.add_many([
            _chunk("c_nolan", "Christopher Nolan directed Inception and The Dark Knight."),
            _chunk("c_food",  "The recipe calls for two cups of flour and butter."),
        ])
        results = repo.search_bm25("Nolan directed", top_k=5)
        chunk_ids = [r[0] for r in results]
        assert "c_nolan" in chunk_ids
        # Food chunk should NOT appear — it has no overlap with the query
        assert "c_food" not in chunk_ids

    def test_empty_query_returns_empty(self, repo):
        repo.add_many([_chunk("c1", "some text")])
        assert repo.search_bm25("", top_k=5) == []

    def test_whitespace_query_returns_empty(self, repo):
        assert repo.search_bm25("   ", top_k=5) == []

    def test_no_matching_chunks_returns_empty(self, repo):
        repo.add_many([_chunk("c1", "Avengers assembled together.")])
        results = repo.search_bm25("quantum physics neutron star", top_k=5)
        assert results == []

    def test_returns_chunk_id_and_score_tuples(self, repo):
        repo.add_many([_chunk("c1", "Nolan directed Inception.")])
        results = repo.search_bm25("Nolan", top_k=5)
        assert len(results) > 0
        cid, score = results[0]
        assert isinstance(cid, str)
        assert isinstance(score, float)

    def test_top_k_limits_results(self, repo):
        repo.add_many([_chunk(f"c{i}", f"Nolan film number {i}") for i in range(10)])
        results = repo.search_bm25("Nolan film", top_k=3)
        assert len(results) <= 3

    def test_fts5_trigger_fires_on_add_many(self, repo):
        """After add_many, chunks should be searchable via FTS5."""
        repo.add_many([_chunk("c1", "Christopher Nolan is a filmmaker.")])
        results = repo.search_bm25("Christopher Nolan", top_k=5)
        assert len(results) > 0
        assert results[0][0] == "c1"

    def test_multiple_matching_chunks_all_returned(self, repo):
        repo.add_many([
            _chunk("c1", "Nolan made Inception."),
            _chunk("c2", "Nolan directed The Dark Knight."),
            _chunk("c3", "Spielberg made Jaws."),
        ])
        results = repo.search_bm25("Nolan", top_k=10)
        ids = [r[0] for r in results]
        assert "c1" in ids
        assert "c2" in ids
