from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GRC_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Providers: "fake" keeps tests/POC offline and free.
    llm_provider: str = "fake"
    embedding_provider: str = "fake"

    # Anthropic (only used when llm_provider == "anthropic")
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-6"

    # Embeddings
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024

    # Stores
    sqlite_path: str = "data/graphrag_compare.db"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "graphrag123"
    milvus_host: str = "localhost"
    milvus_port: int = 19530

    # Raw document storage
    raw_docs_dir: str = "data/raw"

    # External APIs
    tmdb_api_key: str = ""
    wikipedia_language: str = "en"
    wikipedia_user_agent: str = "graphrag-compare/0.1 (learning project)"
