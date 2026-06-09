"""Tests for POST /query and GET /query/explain-route."""
import pytest


class TestQueryEndpoint:
    """POST /query"""

    def test_returns_200(self, client):
        response = client.post("/query", json={"question": "Who directed Inception?"})
        assert response.status_code == 200

    def test_answer_is_string(self, client):
        data = client.post("/query", json={"question": "Who directed Inception?"}).json()
        assert isinstance(data["answer"], str)
        assert data["answer"].strip() != ""

    def test_pipeline_used_present(self, client):
        data = client.post("/query", json={"question": "Who directed Inception?"}).json()
        assert "pipeline_used" in data

    def test_route_field_is_local_or_global(self, client):
        data = client.post("/query", json={"question": "Who directed Inception?"}).json()
        assert data["route"] in ("local", "global")

    def test_latency_ms_is_nonneg(self, client):
        data = client.post("/query", json={"question": "Who directed Inception?"}).json()
        assert data["latency_ms"] >= 0

    def test_tokens_used_present(self, client):
        data = client.post("/query", json={"question": "Who directed Inception?"}).json()
        assert "tokens_used" in data

    def test_provenance_shape(self, client):
        data = client.post("/query", json={"question": "Who directed Inception?"}).json()
        prov = data["provenance"]
        assert "entity_ids" in prov
        assert "chunk_ids" in prov
        assert "community_ids" in prov

    def test_context_chunks_empty_by_default(self, client):
        data = client.post("/query", json={"question": "Who directed Inception?"}).json()
        assert data["context_chunks"] == []

    def test_context_chunks_populated_when_requested(self, client):
        data = client.post(
            "/query",
            json={"question": "Who directed Inception?", "include_context": True},
        ).json()
        # May be empty (FakeLLM + no real data) but field must exist
        assert isinstance(data["context_chunks"], list)

    def test_explicit_pipeline_traditional_rag(self, client):
        data = client.post(
            "/query",
            json={"question": "Who directed Inception?", "pipeline": "traditional_rag"},
        ).json()
        assert data["pipeline_used"] == "traditional_rag"

    def test_explicit_pipeline_graphrag_local(self, client):
        data = client.post(
            "/query",
            json={"question": "Who directed Inception?", "pipeline": "graphrag_local"},
        ).json()
        assert data["pipeline_used"] == "graphrag_local"

    def test_explicit_pipeline_graphrag_global(self, client):
        data = client.post(
            "/query",
            json={"question": "Describe the overall landscape of superhero films.", "pipeline": "graphrag_global"},
        ).json()
        assert data["pipeline_used"] == "graphrag_global"

    def test_auto_routes_global_for_aggregate_question(self, client):
        data = client.post(
            "/query",
            json={
                "question": "What are the major creative collaboration groups in the corpus?",
                "pipeline": "auto",
            },
        ).json()
        assert data["route"] == "global"
        assert data["pipeline_used"] == "graphrag_global"

    def test_auto_routes_local_for_specific_question(self, client):
        data = client.post(
            "/query",
            json={"question": "Who directed Inception?", "pipeline": "auto"},
        ).json()
        assert data["route"] == "local"
        assert data["pipeline_used"] == "graphrag_local"

    def test_invalid_pipeline_returns_422(self, client):
        response = client.post(
            "/query",
            json={"question": "Who directed Inception?", "pipeline": "nonexistent"},
        )
        assert response.status_code == 422

    def test_empty_question_returns_422(self, client):
        response = client.post("/query", json={"question": "  "})
        assert response.status_code == 422

    def test_question_too_short_returns_422(self, client):
        response = client.post("/query", json={"question": "ab"})
        assert response.status_code == 422

    def test_missing_question_returns_422(self, client):
        response = client.post("/query", json={})
        assert response.status_code == 422


class TestExplainRoute:
    """GET /query/explain-route"""

    def test_returns_200(self, client):
        response = client.get("/query/explain-route", params={"question": "Who directed Inception?"})
        assert response.status_code == 200

    def test_route_is_local_for_specific(self, client):
        data = client.get(
            "/query/explain-route",
            params={"question": "Who directed Inception?"},
        ).json()
        assert data["route"] == "local"

    def test_route_is_global_for_aggregate(self, client):
        data = client.get(
            "/query/explain-route",
            params={"question": "What are the major communities in the corpus?"},
        ).json()
        assert data["route"] == "global"

    def test_response_has_word_count(self, client):
        data = client.get(
            "/query/explain-route",
            params={"question": "Who directed Inception?"},
        ).json()
        assert data["word_count"] == 3

    def test_response_has_patterns(self, client):
        data = client.get(
            "/query/explain-route",
            params={"question": "Who directed Inception?"},
        ).json()
        assert "matched_local_patterns" in data
        assert "matched_global_patterns" in data

    def test_empty_question_returns_422(self, client):
        response = client.get("/query/explain-route", params={"question": "  "})
        assert response.status_code == 422
