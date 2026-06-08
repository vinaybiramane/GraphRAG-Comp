from graphrag_compare.config import Settings


def test_defaults_are_local_and_safe():
    s = Settings(_env_file=None)
    assert s.llm_provider == "fake"
    assert s.embedding_provider == "fake"
    assert s.sqlite_path.endswith(".db")
    assert s.neo4j_uri.startswith("bolt://")
    assert s.milvus_host == "localhost"


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("GRC_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("GRC_NEO4J_URI", "bolt://db:7687")
    s = Settings(_env_file=None)
    assert s.llm_provider == "anthropic"
    assert s.neo4j_uri == "bolt://db:7687"
