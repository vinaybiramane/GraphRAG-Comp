from graphrag_compare.ingestion.corpus import (
    FRANCHISE_COLLECTIONS,
    CorpusEntry,
    build_corpus,
)


def test_corpus_entries_have_required_fields():
    entries = build_corpus()
    assert len(entries) >= 150
    first = entries[0]
    assert isinstance(first, CorpusEntry)
    assert first.tmdb_id > 0
    assert first.title
    assert first.franchise


def test_mcu_is_fully_included():
    entries = build_corpus()
    mcu = [e for e in entries if e.franchise == "MCU"]
    assert len(mcu) >= 30


def test_no_duplicate_tmdb_ids():
    entries = build_corpus()
    ids = [e.tmdb_id for e in entries]
    assert len(ids) == len(set(ids))


def test_franchise_collections_defined():
    assert "MCU" in FRANCHISE_COLLECTIONS
    assert "Star Wars" in FRANCHISE_COLLECTIONS
    assert "Harry Potter" in FRANCHISE_COLLECTIONS
