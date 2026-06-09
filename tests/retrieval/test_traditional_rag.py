"""Tests for TraditionalRAGPipeline — hybrid BM25 + vector retrieval."""

from unittest.mock import MagicMock

import pytest

from graphrag_compare.adapters.llm.fake import FakeLLM
from graphrag_compare.core.models import Chunk, QueryResult
from graphrag_compare.core.ports.repositories import VectorSearchResult
from graphrag_compare.retrieval.traditional import (
    TraditionalRAGConfig,
    TraditionalRAGPipeline,
    _reciprocal_rank_fusion,
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id, doc_id="d0", text=text,
        char_start=0, char_end=len(text), ordinal=0,
    )


def _make_pipeline(
    vector_results=None,
    bm25_results=None,
    chunks=None,
    answer="Test answer",
):
    """Build a TraditionalRAGPipeline with fully mocked repos."""
    vector_repo = MagicMock()
    vector_repo.search.return_value = vector_results or []

    chunk_repo = MagicMock()
    chunk_repo.search_bm25.return_value = bm25_results or []
    chunk_repo.get_by_ids.return_value = chunks or []

    embedder = MagicMock()
    embedder.embed.return_value = [[0.1] * 10]  # tiny fake vector

    llm = FakeLLM(responses=[answer])

    config = TraditionalRAGConfig(vector_top_k=5, bm25_top_k=5, final_top_k=3)
    return TraditionalRAGPipeline(
        chunk_repo=chunk_repo,
        vector_repo=vector_repo,
        embedder=embedder,
        llm=llm,
        config=config,
    )


# ── RRF unit tests ─────────────────────────────────────────────────────────────

class TestRRF:
    def test_both_lists_empty(self):
        result = _reciprocal_rank_fusion([], [])
        assert result == []

    def test_only_vector_results(self):
        vector = [("c1", 0.9), ("c2", 0.7), ("c3", 0.5)]
        result = _reciprocal_rank_fusion(vector, [])
        assert result == ["c1", "c2", "c3"]

    def test_only_bm25_results(self):
        bm25 = [("c2", -1.0), ("c1", -2.0)]
        result = _reciprocal_rank_fusion([], bm25)
        assert result == ["c2", "c1"]

    def test_agreement_boosts_rank(self):
        """A chunk ranked #1 in BOTH lists should dominate."""
        vector = [("c1", 0.9), ("c2", 0.7)]
        bm25   = [("c1", -1.0), ("c3", -2.0)]
        result = _reciprocal_rank_fusion(vector, bm25)
        # c1 appears in both at rank 1 → highest RRF score
        assert result[0] == "c1"

    def test_disagreement_ranks_both(self):
        """Chunks unique to one list still appear in merged output."""
        vector = [("c1", 0.9)]
        bm25   = [("c2", -1.0)]
        result = _reciprocal_rank_fusion(vector, bm25)
        assert set(result) == {"c1", "c2"}

    def test_deduplication(self):
        """The same chunk_id from both lists should appear only once."""
        vector = [("c1", 0.9)]
        bm25   = [("c1", -0.5)]
        result = _reciprocal_rank_fusion(vector, bm25)
        assert result.count("c1") == 1


# ── Pipeline integration tests ─────────────────────────────────────────────────

class TestTraditionalRAGPipeline:
    def test_query_returns_query_result(self):
        chunks = [_chunk("c1", "Inception was directed by Christopher Nolan.")]
        pipeline = _make_pipeline(
            vector_results=[VectorSearchResult(chunk_id="c1", score=0.9)],
            bm25_results=[("c1", -1.0)],
            chunks=chunks,
            answer="Christopher Nolan directed Inception.",
        )
        result = pipeline.query("Who directed Inception?")
        assert isinstance(result, QueryResult)
        assert result.pipeline == "traditional_rag"

    def test_answer_is_non_empty(self):
        chunks = [_chunk("c1", "Nolan made Inception in 2010.")]
        pipeline = _make_pipeline(
            vector_results=[VectorSearchResult(chunk_id="c1", score=0.9)],
            chunks=chunks,
            answer="Nolan directed Inception.",
        )
        result = pipeline.query("Who directed Inception?")
        assert result.answer.strip() != ""

    def test_provenance_contains_chunk_ids(self):
        chunks = [_chunk("c1", "text"), _chunk("c2", "more text")]
        pipeline = _make_pipeline(
            vector_results=[
                VectorSearchResult(chunk_id="c1", score=0.9),
                VectorSearchResult(chunk_id="c2", score=0.7),
            ],
            chunks=chunks,
        )
        result = pipeline.query("test question")
        assert "c1" in result.provenance.chunk_ids or "c2" in result.provenance.chunk_ids

    def test_context_chunks_populated(self):
        chunks = [_chunk("c1", "Nolan directed Inception.")]
        pipeline = _make_pipeline(
            vector_results=[VectorSearchResult(chunk_id="c1", score=0.9)],
            chunks=chunks,
        )
        result = pipeline.query("test")
        assert len(result.context_chunks) > 0
        assert result.context_chunks[0] == "Nolan directed Inception."

    def test_no_results_returns_graceful_answer(self):
        """When both searches return nothing, pipeline returns a graceful fallback."""
        pipeline = _make_pipeline(
            vector_results=[],
            bm25_results=[],
            chunks=[],
        )
        result = pipeline.query("Who directed Inception?")
        assert result.answer != ""
        assert result.pipeline == "traditional_rag"

    def test_vector_only_works_when_bm25_empty(self):
        """Pipeline works correctly when BM25 returns nothing (e.g. stop-word query)."""
        chunks = [_chunk("c1", "Nolan made Inception.")]
        pipeline = _make_pipeline(
            vector_results=[VectorSearchResult(chunk_id="c1", score=0.9)],
            bm25_results=[],   # BM25 returns nothing
            chunks=chunks,
            answer="Nolan directed it.",
        )
        result = pipeline.query("film director?")
        assert result.answer != ""

    def test_latency_ms_is_positive(self):
        pipeline = _make_pipeline(
            vector_results=[VectorSearchResult(chunk_id="c1", score=0.9)],
            chunks=[_chunk("c1", "text")],
        )
        result = pipeline.query("test")
        assert result.latency_ms >= 0

    def test_satisfies_retrieval_protocol(self):
        from graphrag_compare.core.ports.retrieval import RetrievalPipeline
        pipeline = _make_pipeline()
        assert isinstance(pipeline, RetrievalPipeline)
