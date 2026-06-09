"""Tests for the query router — the heuristic that classifies questions
into LOCAL (entity-specific) or GLOBAL (aggregate/thematic) retrieval mode."""

import pytest
from graphrag_compare.retrieval.router import RouteMode, explain_route, route


class TestGlobalRouting:
    """Questions that should route to GLOBAL search."""

    def test_what_are_communities(self):
        assert route("What are the major collaboration groups in Hollywood?") == RouteMode.GLOBAL

    def test_describe_overall(self):
        assert route("Describe the overall themes in the corpus.") == RouteMode.GLOBAL

    def test_list_all(self):
        assert route("List all the major directors in the collection.") == RouteMode.GLOBAL

    def test_compare_groups(self):
        assert route("Compare Nolan's collaborators vs Spielberg's collaborators.") == RouteMode.GLOBAL

    def test_most_commonly(self):
        assert route("Which actors most commonly appear across multiple franchises?") == RouteMode.GLOBAL

    def test_in_general(self):
        assert route("What kinds of stories are told in general?") == RouteMode.GLOBAL

    def test_communities_keyword(self):
        assert route("What communities exist in the movie graph?") == RouteMode.GLOBAL

    def test_tend_to(self):
        assert route("What genres tend to win the most awards?") == RouteMode.GLOBAL


class TestLocalRouting:
    """Questions that should route to LOCAL search."""

    def test_who_directed(self):
        assert route("Who directed Inception?") == RouteMode.LOCAL

    def test_acted_in(self):
        assert route("Which actors appeared in The Dark Knight?") == RouteMode.LOCAL

    def test_what_year(self):
        assert route("What year was Avengers Endgame released?") == RouteMode.LOCAL

    def test_connection_between(self):
        assert route("How is Christian Bale connected to Marvel?") == RouteMode.LOCAL

    def test_who_played(self):
        assert route("Who played Iron Man?") == RouteMode.LOCAL

    def test_when_was(self):
        assert route("When was Interstellar released?") == RouteMode.LOCAL

    def test_short_proper_noun(self):
        # Short question + proper noun → local
        assert route("Inception director?") == RouteMode.LOCAL

    def test_which_actor(self):
        assert route("Which actor has appeared in both MCU and DCEU films?") == RouteMode.LOCAL


class TestForceMode:
    """Force mode always wins regardless of question content."""

    def test_force_global_overrides_local_question(self):
        q = "Who directed Inception?"  # normally LOCAL
        assert route(q, force_mode=RouteMode.GLOBAL) == RouteMode.GLOBAL

    def test_force_local_overrides_global_question(self):
        q = "What are the major communities?"  # normally GLOBAL
        assert route(q, force_mode=RouteMode.LOCAL) == RouteMode.LOCAL

    def test_force_none_uses_heuristic(self):
        q = "What are the major communities?"
        assert route(q, force_mode=None) == RouteMode.GLOBAL


class TestExplainRoute:
    """explain_route returns a dict with all relevant debug info."""

    def test_explain_returns_dict(self):
        result = explain_route("Who directed Inception?")
        assert isinstance(result, dict)
        assert "route" in result
        assert "question" in result
        assert "word_count" in result

    def test_explain_global_has_matched_pattern(self):
        result = explain_route("What are the major collaboration groups?")
        assert result["route"] == "global"
        assert len(result["matched_global_patterns"]) > 0

    def test_explain_local_has_proper_nouns(self):
        result = explain_route("Who directed Inception?")
        assert result["route"] == "local"
        # "Inception" should be detected as a proper noun
        assert "Inception" in result["proper_nouns_found"] or result["matched_local_patterns"]
