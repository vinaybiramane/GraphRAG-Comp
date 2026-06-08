from graphrag_compare.ingestion.chunker import chunk_article
from graphrag_compare.ingestion.wikipedia import WikipediaArticle
from graphrag_compare.core.models import Chunk


def _make_article(sections: dict[str, str]) -> WikipediaArticle:
    full = "\n\n".join(f"== {k} ==\n{v}" for k, v in sections.items())
    return WikipediaArticle(
        title="Test Movie",
        url="https://en.wikipedia.org/wiki/Test_Movie",
        summary="A test movie.",
        full_text=full,
        sections=sections,
    )


def test_chunks_have_correct_doc_id():
    article = _make_article({"Plot": "Hero saves the day."})
    chunks = chunk_article("movie:1", article, max_chars=500)
    assert all(c.doc_id == "movie:1" for c in chunks)


def test_chunks_preserve_section_name():
    article = _make_article({"Plot": "Hero saves the day.", "Cast": "Actor A plays Hero."})
    chunks = chunk_article("movie:1", article, max_chars=500)
    sections = {c.section for c in chunks}
    assert "Plot" in sections
    assert "Cast" in sections


def test_chunks_have_non_overlapping_ordinals():
    article = _make_article({"Plot": "A " * 300, "Cast": "B " * 300})
    chunks = chunk_article("movie:1", article, max_chars=200)
    ordinals = [c.ordinal for c in chunks]
    assert ordinals == list(range(len(ordinals)))


def test_chunk_ids_are_unique():
    article = _make_article({"Plot": "A " * 300})
    chunks = chunk_article("movie:1", article, max_chars=100)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_long_section_is_split():
    long_text = "word " * 400
    article = _make_article({"Plot": long_text})
    chunks = chunk_article("movie:1", article, max_chars=300)
    assert len(chunks) > 1


def test_char_range_is_valid():
    article = _make_article({"Plot": "Short text."})
    chunks = chunk_article("movie:1", article, max_chars=500)
    for c in chunks:
        assert c.char_start >= 0
        assert c.char_end > c.char_start
