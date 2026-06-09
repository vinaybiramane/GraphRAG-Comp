from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class Document(BaseModel):
    """A raw source document (e.g., a Wikipedia article) before chunking."""

    doc_id: str
    title: str
    source: str  # e.g. "wikipedia"
    source_ref: str  # URL or page id
    raw_text: str
    metadata: dict = Field(default_factory=dict)


class Chunk(BaseModel):
    """A structure-aware slice of a Document, with full provenance back to source."""

    chunk_id: str
    doc_id: str
    text: str
    section: str | None = None
    char_start: int
    char_end: int
    ordinal: int = Field(ge=0)

    @model_validator(mode='after')
    def char_range_is_valid(self) -> 'Chunk':
        if self.char_start > self.char_end:
            raise ValueError(f"char_start ({self.char_start}) must be <= char_end ({self.char_end})")
        return self


class Entity(BaseModel):
    """A node in the knowledge graph (e.g., a Person or Movie)."""

    entity_id: str
    name: str
    type: str  # Person | Movie | Studio | Genre | Character | Award
    attributes: dict = Field(default_factory=dict)


class Relationship(BaseModel):
    """A directed edge between two entities, with evidence back to chunks."""

    relationship_id: str
    source_id: str
    target_id: str
    type: str  # ACTED_IN | DIRECTED | WROTE | PRODUCED | ...
    evidence_chunk_ids: list[str] = Field(default_factory=list)
    attributes: dict = Field(default_factory=dict)


class Community(BaseModel):
    """A detected cluster of entities plus its LLM-generated summary."""

    community_id: str
    level: int
    member_entity_ids: list[str] = Field(default_factory=list)
    summary: str = ""


class Provenance(BaseModel):
    """What a query answer was grounded in. First-class, auditable output."""

    entity_ids: list[str] = Field(default_factory=list)
    relationship_ids: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    community_ids: list[str] = Field(default_factory=list)


class QueryResult(BaseModel):
    """Unified output from any retrieval pipeline.

    Why a shared model across all three pipelines?
    Plan 05 (Evaluation) compares Traditional RAG, GraphRAG Local, and GraphRAG
    Global on identical questions. Every metric (faithfulness, relevance, latency,
    cost) is computed from this model. A shared schema means Plan 05 has zero
    knowledge of which pipeline produced the result — it just evaluates the fields.

    context_chunks:
        The exact text snippets fed to the LLM as context. Stored here so the
        LLM-as-judge can check faithfulness without re-running retrieval. This is
        the "what did the model see?" audit trail.

    tokens_used:
        Sum of input + output tokens. Tracks the cost difference — GraphRAG local/
        global typically uses more tokens than traditional RAG because the context
        includes entity/relationship lists on top of chunk text.
    """

    answer: str
    provenance: Provenance
    pipeline: str           # "traditional_rag" | "graphrag_local" | "graphrag_global"
    latency_ms: float = 0.0
    tokens_used: int = 0
    context_chunks: list[str] = Field(default_factory=list)
