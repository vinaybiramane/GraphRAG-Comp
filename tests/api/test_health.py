"""Tests for GET /health."""


class TestHealth:
    def test_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_status_is_ok(self, client):
        data = client.get("/health").json()
        assert data["status"] == "ok"

    def test_version_present(self, client):
        data = client.get("/health").json()
        assert "version" in data
        assert data["version"] != ""

    def test_llm_provider_is_fake(self, client):
        data = client.get("/health").json()
        assert data["llm_provider"] == "fake"

    def test_embedding_provider_is_fake(self, client):
        data = client.get("/health").json()
        assert data["embedding_provider"] == "fake"

    def test_response_schema(self, client):
        data = client.get("/health").json()
        assert set(data.keys()) >= {"status", "version", "llm_provider", "embedding_provider"}
