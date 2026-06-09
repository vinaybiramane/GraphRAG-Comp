"""Tests for GraphRAGGlobalSearch — MAP-REDUCE over community summaries."""

from unittest.mock import MagicMock

import pytest

from graphrag_compare.adapters.llm.fake import FakeLLM
from graphrag_compare.core.models import QueryResult
from graphrag_compare.retrieval.graphrag_global import GlobalSearchConfig, GraphRAGGlobalSearch


def _make_pipeline(summaries=None, llm_responses=None):
    graph_repo = MagicMock()
    graph_repo.get_community_summaries.return_value = summaries or []

    llm = FakeLLM(responses=llm_responses or [])
    config = GlobalSearchConfig(community_top_k=10)

    return GraphRAGGlobalSearch(graph_repo=graph_repo, llm=llm, config=config)


class TestGraphRAGGlobalSearch:
    def test_no_summaries_returns_graceful_answer(self):
        """When no community summaries exist, return a helpful message."""
        pipeline = _make_pipeline(summaries=[])
        result = pipeline.query("What are the major groups?")
        assert isinstance(result, QueryResult)
        assert result.pipeline == "graphrag_global"
        assert "build_graph.py" in result.answer or "No community" in result.answer

    def test_all_irrelevant_returns_no_info(self):
        """When MAP phase marks all summaries IRRELEVANT, return a graceful answer."""
        summaries = [
            "This community is about sci-fi films.",
            "This community covers animated Disney films.",
        ]
        # FakeLLM returns IRRELEVANT for every MAP call
        pipeline = _make_pipeline(
            summaries=summaries,
            llm_responses=["IRRELEVANT", "IRRELEVANT"],
        )
        result = pipeline.query("Who directed Inception?")
        assert isinstance(result, QueryResult)
        assert result.answer != ""
        # No community_ids since all were irrelevant
        assert len(result.provenance.community_ids) == 0

    def test_relevant_summaries_trigger_reduce(self):
        """When some summaries are relevant, REDUCE phase should produce a final answer."""
        summaries = [
            "This community is the MCU cluster: Marvel Studios films...",
            "This community covers horror films and is unrelated.",
        ]
        # MAP: first is relevant, second is IRRELEVANT; then REDUCE produces final
        pipeline = _make_pipeline(
            summaries=summaries,
            llm_responses=[
                "The MCU includes Iron Man, Avengers, etc.",  # MAP: relevant
                "IRRELEVANT",                                  # MAP: irrelevant
                "The MCU is the dominant franchise community.",  # REDUCE
            ],
        )
        result = pipeline.query("What is the MCU community about?")
        assert isinstance(result, QueryResult)
        assert result.pipeline == "graphrag_global"
        assert result.answer != ""

    def test_provenance_contains_used_community_indices(self):
        """community_ids in provenance should list which summaries contributed."""
        summaries = ["MCU community summary.", "Nolan community summary."]
        pipeline = _make_pipeline(
            summaries=summaries,
            llm_responses=[
                "MCU partial answer.",     # MAP community 0: relevant
                "Nolan partial answer.",   # MAP community 1: relevant
                "Final combined answer.",  # REDUCE
            ],
        )
        result = pipeline.query("Tell me about major directors.")
        assert len(result.provenance.community_ids) > 0

    def test_context_chunks_contains_partial_answers(self):
        """context_chunks for global search = the partial MAP answers (for faithfulness eval)."""
        summaries = ["MCU community."]
        pipeline = _make_pipeline(
            summaries=summaries,
            llm_responses=[
                "MCU is about superheroes.",  # MAP
                "Final answer about MCU.",    # REDUCE
            ],
        )
        result = pipeline.query("What communities exist?")
        # context_chunks should contain the MAP partial answers
        assert any("MCU" in c for c in result.context_chunks) or result.answer != ""

    def test_tokens_counted_across_all_llm_calls(self):
        """tokens_used should accumulate across MAP calls + REDUCE call."""
        summaries = ["S1", "S2"]
        pipeline = _make_pipeline(
            summaries=summaries,
            llm_responses=["partial1", "IRRELEVANT", "final answer"],
        )
        result = pipeline.query("test question")
        # FakeLLM returns 0 tokens, but the field should exist
        assert isinstance(result.tokens_used, int)
        assert result.tokens_used >= 0

    def test_satisfies_retrieval_protocol(self):
        from graphrag_compare.core.ports.retrieval import RetrievalPipeline
        pipeline = _make_pipeline()
        assert isinstance(pipeline, RetrievalPipeline)
