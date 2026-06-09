"""Tests for GraphRAGLocalSearch — entity-traversal retrieval pipeline."""

from unittest.mock import MagicMock

import pytest

from graphrag_compare.adapters.llm.fake import FakeLLM
from graphrag_compare.core.models import Chunk, Entity, QueryResult, Relationship
from graphrag_compare.core.ports.repositories import VectorSearchResult
from graphrag_compare.retrieval.graphrag_local import GraphRAGLocalSearch, LocalSearchConfig


def _entity(eid: str, name: str, etype: str = "Person") -> Entity:
    return Entity(entity_id=eid, name=name, type=etype)


def _rel(rid: str, src: str, tgt: str, rtype: str, chunk_ids=None) -> Relationship:
    return Relationship(
        relationship_id=rid, source_id=src, target_id=tgt,
        type=rtype, evidence_chunk_ids=chunk_ids or [],
    )


def _chunk(cid: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=cid, doc_id="d0", text=text,
        char_start=0, char_end=len(text), ordinal=0,
    )


def _make_pipeline(
    entry_entities=None,
    neighbours=None,
    entity_rels=None,
    chunks=None,
    answer="GraphRAG local answer.",
):
    graph_repo = MagicMock()
    graph_repo.search_entities_by_name.return_value = entry_entities or []
    graph_repo.get_neighbors.return_value = neighbours or []
    graph_repo.get_entity_relationships.return_value = entity_rels or []

    chunk_repo = MagicMock()
    chunk_repo.get_by_ids.return_value = chunks or []

    vector_repo = MagicMock()
    vector_repo.search.return_value = []

    embedder = MagicMock()
    embedder.embed.return_value = [[0.1] * 10]

    llm = FakeLLM(responses=[answer])
    config = LocalSearchConfig(entity_top_k=3, traversal_hops=2)

    return GraphRAGLocalSearch(
        graph_repo=graph_repo,
        chunk_repo=chunk_repo,
        vector_repo=vector_repo,
        embedder=embedder,
        llm=llm,
        config=config,
    )


class TestGraphRAGLocalSearch:
    def test_query_returns_query_result(self):
        nolan = _entity("person:nolan", "Christopher Nolan")
        inception = _entity("movie:inception", "Inception", "Movie")
        rel = _rel("rel:0", "person:nolan", "movie:inception", "DIRECTED", ["c1"])
        chunks = [_chunk("c1", "Nolan directed Inception.")]

        pipeline = _make_pipeline(
            entry_entities=[nolan],
            neighbours=[inception],
            entity_rels=[rel],
            chunks=chunks,
        )
        result = pipeline.query("Who directed Inception?")
        assert isinstance(result, QueryResult)
        assert result.pipeline == "graphrag_local"

    def test_entity_ids_in_provenance(self):
        nolan = _entity("person:nolan", "Christopher Nolan")
        inception = _entity("movie:inception", "Inception", "Movie")
        rel = _rel("rel:0", "person:nolan", "movie:inception", "DIRECTED", ["c1"])
        chunks = [_chunk("c1", "Nolan directed Inception.")]

        pipeline = _make_pipeline(
            entry_entities=[nolan],
            neighbours=[inception],
            entity_rels=[rel],
            chunks=chunks,
        )
        result = pipeline.query("Who directed Inception?")
        assert "person:nolan" in result.provenance.entity_ids

    def test_relationship_ids_in_provenance(self):
        nolan = _entity("person:nolan", "Christopher Nolan")
        inception = _entity("movie:inception", "Inception", "Movie")
        rel = _rel("rel:0", "person:nolan", "movie:inception", "DIRECTED", ["c1"])
        chunks = [_chunk("c1", "text")]

        pipeline = _make_pipeline(
            entry_entities=[nolan],
            entity_rels=[rel],
            chunks=chunks,
        )
        result = pipeline.query("test")
        assert "rel:0" in result.provenance.relationship_ids

    def test_fallback_to_vector_when_no_entities_found(self):
        """If entity resolution returns nothing, pipeline falls back to vector search."""
        vector_repo = MagicMock()
        vector_repo.search.return_value = [VectorSearchResult(chunk_id="c1", score=0.9)]

        chunk_repo = MagicMock()
        chunk_repo.get_by_ids.return_value = [_chunk("c1", "Nolan made Inception.")]

        graph_repo = MagicMock()
        graph_repo.search_entities_by_name.return_value = []   # no entities found
        graph_repo.get_neighbors.return_value = []
        graph_repo.get_entity_relationships.return_value = []

        embedder = MagicMock()
        embedder.embed.return_value = [[0.1] * 10]

        llm = FakeLLM(responses=["Fallback answer."])
        pipeline = GraphRAGLocalSearch(
            graph_repo=graph_repo,
            chunk_repo=chunk_repo,
            vector_repo=vector_repo,
            embedder=embedder,
            llm=llm,
        )

        result = pipeline.query("Who directed Inception?")
        # Should still return a result (not crash)
        assert isinstance(result, QueryResult)
        assert result.answer != ""
        # Vector search should have been called as fallback
        vector_repo.search.assert_called_once()

    def test_no_entities_no_vector_returns_graceful_answer(self):
        """If nothing found anywhere, graceful fallback answer returned."""
        pipeline = _make_pipeline(
            entry_entities=[],
            neighbours=[],
            entity_rels=[],
            chunks=[],
        )
        # vector_repo.search returns [] by default in _make_pipeline
        result = pipeline.query("Who directed Inception?")
        assert isinstance(result, QueryResult)
        assert result.answer != ""

    def test_context_chunks_populated(self):
        nolan = _entity("person:nolan", "Christopher Nolan")
        rel = _rel("rel:0", "person:nolan", "movie:inception", "DIRECTED", ["c1"])
        chunks = [_chunk("c1", "Nolan directed Inception in 2010.")]

        pipeline = _make_pipeline(
            entry_entities=[nolan],
            entity_rels=[rel],
            chunks=chunks,
        )
        result = pipeline.query("test")
        assert "Nolan directed Inception in 2010." in result.context_chunks

    def test_satisfies_retrieval_protocol(self):
        from graphrag_compare.core.ports.retrieval import RetrievalPipeline
        pipeline = _make_pipeline()
        assert isinstance(pipeline, RetrievalPipeline)
