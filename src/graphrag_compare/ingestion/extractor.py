from __future__ import annotations

import json
import logging

from graphrag_compare.core.models import Entity, Relationship
from graphrag_compare.core.ports.llm import LLMMessage, LLMProvider

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a knowledge graph extractor for movie domain text.

Extract entities and relationships from the given text chunk.

Entity types: Person, Movie, Studio, Genre, Character, Award
Relationship types: ACTED_IN, DIRECTED, WROTE, PRODUCED, BELONGS_TO_GENRE,
  PRODUCED_BY, PLAYED_CHARACTER, PART_OF_COLLECTION, WON, NOMINATED_FOR

Rules:
- entity_id format: "<type_lowercase>:<name_snake_case>" e.g. "person:christopher_nolan"
- relationship_id format: "rel:<source_id>:<type_lowercase>:<target_id>"
- Only extract what is explicitly stated in the text
- Return ONLY valid JSON, no explanation

Output format:
{
  "entities": [
    {"entity_id": "...", "name": "...", "type": "..."}
  ],
  "relationships": [
    {
      "relationship_id": "...",
      "source_id": "...",
      "target_id": "...",
      "type": "...",
      "evidence_chunk_ids": ["<chunk_id>"]
    }
  ]
}"""

_USER_TEMPLATE = """Text chunk (chunk_id: {chunk_id}, doc_id: {doc_id}):
---
{text}
---
Extract entities and relationships. Return JSON only."""


class EntityRelationExtractor:
    """Uses an LLM to extract entities and relationships from a text chunk.

    Why LLM-based (vs rule-based)?
    - Movie text is complex prose, not structured tables
    - Relationships are implicit: "directed by" → DIRECTED, "starring" → ACTED_IN
    - LLMs generalize across many phrasings without brittle regex patterns

    Always returns ([], []) on any failure — graceful degradation is critical
    when processing 10,000 chunks that will hit occasional LLM quirks.
    """

    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    def extract(
        self, chunk_id: str, text: str, doc_id: str
    ) -> tuple[list[Entity], list[Relationship]]:
        messages = [
            LLMMessage(role="system", content=_SYSTEM_PROMPT),
            LLMMessage(
                role="user",
                content=_USER_TEMPLATE.format(
                    chunk_id=chunk_id, doc_id=doc_id, text=text[:2000]
                ),
            ),
        ]
        response = self._llm.complete(messages, temperature=0.0, max_tokens=2048)

        try:
            raw = response.text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            data = json.loads(raw)
        except (json.JSONDecodeError, IndexError) as e:
            logger.warning("Failed to parse extraction JSON for chunk %s: %s", chunk_id, e)
            return [], []

        entities: list[Entity] = []
        for e in data.get("entities", []):
            try:
                entities.append(Entity(
                    entity_id=e["entity_id"],
                    name=e["name"],
                    type=e["type"],
                ))
            except (KeyError, Exception) as err:
                logger.debug("Skipping malformed entity: %s — %s", e, err)

        relationships: list[Relationship] = []
        for r in data.get("relationships", []):
            try:
                relationships.append(Relationship(
                    relationship_id=r["relationship_id"],
                    source_id=r["source_id"],
                    target_id=r["target_id"],
                    type=r["type"],
                    evidence_chunk_ids=r.get("evidence_chunk_ids", [chunk_id]),
                ))
            except (KeyError, Exception) as err:
                logger.debug("Skipping malformed relationship: %s — %s", r, err)

        return entities, relationships
