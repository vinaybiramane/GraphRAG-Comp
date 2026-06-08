from graphrag_compare.adapters.llm.fake import FakeLLM
from graphrag_compare.ingestion.extractor import EntityRelationExtractor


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
