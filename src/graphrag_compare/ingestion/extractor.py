from __future__ import annotations

import json
import logging

from graphrag_compare.core.models import Entity, Relationship
from graphrag_compare.core.ports.llm import LLMMessage, LLMProvider

logger = logging.getLogger(__name__)

# Closed vocabularies — must match the system prompt and Neo4j node labels exactly.
# Why freeze them here (not just in the prompt)?
# The LLM occasionally returns e.g. "Film" instead of "Movie", or invents "Concept".
# Without enforcement those become orphan nodes with wrong labels in Neo4j,
# breaking Cypher queries like MATCH (m:Movie). Filter early, log at DEBUG only
# because deviation is expected at ~5% of extractions — not worth WARNING spam.
VALID_ENTITY_TYPES: frozenset[str] = frozenset({
    "Person", "Movie", "Studio", "Genre", "Character", "Award",
})

VALID_RELATIONSHIP_TYPES: frozenset[str] = frozenset({
    "ACTED_IN", "DIRECTED", "WROTE", "PRODUCED",
    "BELONGS_TO_GENRE", "PRODUCED_BY", "PLAYED_CHARACTER",
    "PART_OF_COLLECTION", "WON", "NOMINATED_FOR",
})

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
                etype = e["type"]
                if etype not in VALID_ENTITY_TYPES:
                    logger.debug(
                        "Dropping entity with unknown type %r (chunk %s): %s",
                        etype, chunk_id, e.get("entity_id", "?"),
                    )
                    continue
                entities.append(Entity(
                    entity_id=e["entity_id"],
                    name=e["name"],
                    type=etype,
                ))
            except (KeyError, Exception) as err:
                logger.debug("Skipping malformed entity: %s — %s", e, err)

        # Build a set of valid entity_ids so we can skip relationships that
        # reference entities we just dropped (schema mismatch or malformed).
        valid_entity_ids = {en.entity_id for en in entities}

        relationships: list[Relationship] = []
        for r in data.get("relationships", []):
            try:
                rtype = r["type"]
                src = r["source_id"]
                tgt = r["target_id"]
                if rtype not in VALID_RELATIONSHIP_TYPES:
                    logger.debug(
                        "Dropping relationship with unknown type %r (chunk %s)",
                        rtype, chunk_id,
                    )
                    continue
                # Only keep edges whose endpoints were accepted above.
                # This prevents dangling references in Neo4j — a MERGE on a
                # non-existent source/target node would silently create an
                # untyped node if the MATCH returned nothing.
                if src not in valid_entity_ids or tgt not in valid_entity_ids:
                    logger.debug(
                        "Dropping relationship %r — endpoint not in accepted entities",
                        r.get("relationship_id", "?"),
                    )
                    continue
                relationships.append(Relationship(
                    relationship_id=r["relationship_id"],
                    source_id=src,
                    target_id=tgt,
                    type=rtype,
                    evidence_chunk_ids=r.get("evidence_chunk_ids", [chunk_id]),
                ))
            except (KeyError, Exception) as err:
                logger.debug("Skipping malformed relationship: %s — %s", r, err)

        return entities, relationships
