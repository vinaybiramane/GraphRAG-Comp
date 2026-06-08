from graphrag_compare.core.models import (
    Chunk,
    Community,
    Document,
    Entity,
    Provenance,
    Relationship,
)


def test_document_requires_core_fields():
    doc = Document(
        doc_id="movie:inception",
        title="Inception",
        source="wikipedia",
        source_ref="https://en.wikipedia.org/wiki/Inception",
        raw_text="Inception is a 2010 film directed by Christopher Nolan.",
    )
    assert doc.doc_id == "movie:inception"
    assert doc.metadata == {}


def test_chunk_carries_provenance_range():
    chunk = Chunk(
        chunk_id="movie:inception::0",
        doc_id="movie:inception",
        text="Inception is a 2010 film.",
        section="Lead",
        char_start=0,
        char_end=25,
        ordinal=0,
    )
    assert chunk.char_end > chunk.char_start
    assert chunk.ordinal == 0


def test_entity_and_relationship_and_community():
    e = Entity(entity_id="person:nolan", name="Christopher Nolan", type="Person")
    r = Relationship(
        relationship_id="rel:nolan:directed:inception",
        source_id="person:nolan",
        target_id="movie:inception",
        type="DIRECTED",
        evidence_chunk_ids=["movie:inception::0"],
    )
    c = Community(community_id="c1", level=0, member_entity_ids=["person:nolan"], summary="")
    assert e.type == "Person"
    assert r.type == "DIRECTED"
    assert c.level == 0


def test_provenance_defaults_empty():
    p = Provenance()
    assert p.entity_ids == []
    assert p.relationship_ids == []
    assert p.chunk_ids == []
    assert p.community_ids == []


def test_chunk_rejects_invalid_range():
    import pytest
    with pytest.raises(Exception):
        Chunk(
            chunk_id="x",
            doc_id="d",
            text="t",
            char_start=100,
            char_end=5,   # invalid
            ordinal=0,
        )


def test_chunk_rejects_negative_ordinal():
    import pytest
    with pytest.raises(Exception):
        Chunk(
            chunk_id="x",
            doc_id="d",
            text="t",
            char_start=0,
            char_end=5,
            ordinal=-1,  # invalid
        )
