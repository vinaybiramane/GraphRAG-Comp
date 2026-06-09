import json

from graphrag_compare.adapters.llm.fake import FakeLLM
from graphrag_compare.ingestion.extractor import (
    EntityRelationExtractor,
    VALID_ENTITY_TYPES,
    VALID_RELATIONSHIP_TYPES,
)


_FAKE_EXTRACTION = '''
{
  "entities": [
    {"entity_id": "person:nolan", "name": "Christopher Nolan", "type": "Person"},
    {"entity_id": "movie:inception", "name": "Inception", "type": "Movie"}
  ],
  "relationships": [
    {
      "relationship_id": "rel:nolan:directed:inception",
      "source_id": "person:nolan",
      "target_id": "movie:inception",
      "type": "DIRECTED",
      "evidence_chunk_ids": ["movie:27205::0"]
    }
  ]
}
'''


def test_extractor_parses_entities_and_relationships():
    llm = FakeLLM(responses=[_FAKE_EXTRACTION])
    extractor = EntityRelationExtractor(llm=llm)
    entities, relationships = extractor.extract(
        chunk_id="movie:27205::0",
        text="Inception was directed by Christopher Nolan.",
        doc_id="movie:27205",
    )
    assert len(entities) == 2
    assert any(e.name == "Christopher Nolan" for e in entities)
    assert len(relationships) == 1
    assert relationships[0].type == "DIRECTED"


def test_extractor_handles_malformed_json():
    llm = FakeLLM(responses=["this is not json at all"])
    extractor = EntityRelationExtractor(llm=llm)
    entities, rels = extractor.extract(
        chunk_id="x::0", text="Some text.", doc_id="x"
    )
    assert entities == []
    assert rels == []


def test_extractor_handles_empty_response():
    llm = FakeLLM(responses=['{"entities": [], "relationships": []}'])
    extractor = EntityRelationExtractor(llm=llm)
    entities, rels = extractor.extract(chunk_id="x::0", text="No entities here.", doc_id="x")
    assert entities == []
    assert rels == []


# ── Schema enforcement tests ───────────────────────────────────────────────────

def test_valid_entity_types_pass_through():
    """Every type in VALID_ENTITY_TYPES must survive the filter."""
    entities_payload = [
        {"entity_id": f"{t.lower()}:test_{i}", "name": f"Test {i}", "type": t}
        for i, t in enumerate(VALID_ENTITY_TYPES)
    ]
    payload = json.dumps({"entities": entities_payload, "relationships": []})
    llm = FakeLLM(responses=[payload])
    extractor = EntityRelationExtractor(llm=llm)
    entities, _ = extractor.extract(chunk_id="c0", text="text", doc_id="d0")
    assert len(entities) == len(VALID_ENTITY_TYPES)


def test_invalid_entity_type_is_dropped():
    """An entity whose type is not in the schema must be silently dropped."""
    payload = json.dumps({
        "entities": [
            {"entity_id": "film:inception", "name": "Inception", "type": "Film"},      # bad type
            {"entity_id": "movie:inception", "name": "Inception", "type": "Movie"},    # good type
            {"entity_id": "concept:masterpiece", "name": "Masterpiece", "type": "Concept"},  # bad
        ],
        "relationships": [],
    })
    llm = FakeLLM(responses=[payload])
    extractor = EntityRelationExtractor(llm=llm)
    entities, _ = extractor.extract(chunk_id="c0", text="text", doc_id="d0")

    # Only the valid "Movie" entity survives
    assert len(entities) == 1
    assert entities[0].entity_id == "movie:inception"
    assert entities[0].type == "Movie"


def test_valid_relationship_types_pass_through():
    """Every type in VALID_RELATIONSHIP_TYPES must survive the filter."""
    # We need entities for both endpoints of each relationship
    entities_payload = [
        {"entity_id": "person:src", "name": "Src", "type": "Person"},
        {"entity_id": "movie:tgt", "name": "Tgt", "type": "Movie"},
    ]
    rels_payload = [
        {
            "relationship_id": f"rel:person:src:{t.lower()}:movie:tgt",
            "source_id": "person:src",
            "target_id": "movie:tgt",
            "type": t,
            "evidence_chunk_ids": ["c0"],
        }
        for t in VALID_RELATIONSHIP_TYPES
    ]
    payload = json.dumps({"entities": entities_payload, "relationships": rels_payload})
    llm = FakeLLM(responses=[payload])
    extractor = EntityRelationExtractor(llm=llm)
    _, rels = extractor.extract(chunk_id="c0", text="text", doc_id="d0")
    assert len(rels) == len(VALID_RELATIONSHIP_TYPES)


def test_invalid_relationship_type_is_dropped():
    """A relationship whose type is not in the schema must be silently dropped."""
    payload = json.dumps({
        "entities": [
            {"entity_id": "person:nolan", "name": "Nolan", "type": "Person"},
            {"entity_id": "movie:inception", "name": "Inception", "type": "Movie"},
        ],
        "relationships": [
            {
                "relationship_id": "rel:person:nolan:inspired:movie:inception",
                "source_id": "person:nolan",
                "target_id": "movie:inception",
                "type": "INSPIRED",       # not in schema
                "evidence_chunk_ids": ["c0"],
            },
            {
                "relationship_id": "rel:person:nolan:directed:movie:inception",
                "source_id": "person:nolan",
                "target_id": "movie:inception",
                "type": "DIRECTED",       # valid
                "evidence_chunk_ids": ["c0"],
            },
        ],
    })
    llm = FakeLLM(responses=[payload])
    extractor = EntityRelationExtractor(llm=llm)
    _, rels = extractor.extract(chunk_id="c0", text="text", doc_id="d0")

    # Only the DIRECTED relationship survives
    assert len(rels) == 1
    assert rels[0].type == "DIRECTED"


def test_relationship_with_dropped_entity_endpoint_is_removed():
    """A relationship whose source or target entity was dropped (bad type)
    must also be dropped — no dangling references in Neo4j."""
    payload = json.dumps({
        "entities": [
            {"entity_id": "film:inception", "name": "Inception", "type": "Film"},  # bad → dropped
            {"entity_id": "person:nolan", "name": "Nolan", "type": "Person"},      # good
        ],
        "relationships": [
            {
                "relationship_id": "rel:person:nolan:directed:film:inception",
                "source_id": "person:nolan",
                "target_id": "film:inception",   # entity was dropped
                "type": "DIRECTED",
                "evidence_chunk_ids": ["c0"],
            }
        ],
    })
    llm = FakeLLM(responses=[payload])
    extractor = EntityRelationExtractor(llm=llm)
    entities, rels = extractor.extract(chunk_id="c0", text="text", doc_id="d0")

    # Only nolan survives; the relationship references dropped film:inception → also dropped
    assert len(entities) == 1
    assert entities[0].entity_id == "person:nolan"
    assert len(rels) == 0
