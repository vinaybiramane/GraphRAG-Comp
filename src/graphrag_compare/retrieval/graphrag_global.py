from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from graphrag_compare.core.models import Provenance, QueryResult
from graphrag_compare.core.ports.llm import LLMMessage, LLMProvider
from graphrag_compare.core.ports.repositories import GraphRepository

logger = logging.getLogger(__name__)

_IRRELEVANT = "IRRELEVANT"

_MAP_SYSTEM = """You are an analytical assistant. You will be given a community
description from a movie knowledge graph, and a question.

If the community description contains information relevant to the question,
provide a concise partial answer (1-3 sentences) grounded in the community description.

If the community is NOT relevant to the question, respond with exactly: IRRELEVANT

Do not add explanation, preamble, or apology. Be direct."""

_MAP_USER = """Community description:
{summary}

Question: {question}

Partial answer (or IRRELEVANT):"""

_REDUCE_SYSTEM = """You are a synthesis assistant. You will be given several partial
answers from different knowledge clusters in a movie graph database, and a question.

Synthesize these partial answers into one comprehensive, well-structured final answer.
Avoid repeating information. Resolve contradictions by noting them.
If no partial answers are relevant, say you don't have enough information."""

_REDUCE_USER = """Partial answers from different knowledge clusters:

{partials}

Question: {question}

Final comprehensive answer:"""


@dataclass
class GlobalSearchConfig:
    """Tuning parameters for GraphRAG global search.

    community_top_k:
        How many community summaries to consider.
        Communities are sorted by size (largest first), so top-20 covers
        all major collaboration clusters without hitting long-tail noise.

    Why MAP-REDUCE and not one big prompt?
    A naive approach stuffs all 20 summaries into a single prompt:
      20 communities × ~200 words = 4000 tokens just for context.
    For every query, on every run.

    MAP-REDUCE is more token-efficient:
    - MAP: each summary gets a targeted question — LLM only reads 1 summary at a time
    - FILTER: drop IRRELEVANT responses (typically 70-80% of summaries for specific queries)
    - REDUCE: synthesize only the 3-6 relevant partials (~600 tokens context)

    This also mirrors how human analysts work — skim many sources, note relevant
    ones, then synthesize. The MAP phase is trivially parallelizable in production.
    """
    community_top_k: int = 20


class GraphRAGGlobalSearch:
    """GraphRAG global search — thematic reasoning via community summaries.

    This pipeline answers questions that NO retrieval strategy based on individual
    chunks can answer:

    "What are the major creative collaboration groups in Hollywood?"

    No single Wikipedia chunk answers this. It only becomes visible when you look
    at the graph as a whole — the clusters of directors/actors who repeatedly work
    together. Leiden community detection found those clusters; LLM summaries
    described them in prose; this pipeline retrieves and synthesizes those summaries.

    Traditional RAG's fundamental limit:
    Even with perfect retrieval, fetching 10 chunks about individual films cannot
    answer aggregate questions. The chunk space doesn't contain the aggregate.
    The community summary space does. This is the clearest GraphRAG advantage.
    """

    PIPELINE_NAME = "graphrag_global"

    def __init__(
        self,
        graph_repo: GraphRepository,
        llm: LLMProvider,
        config: GlobalSearchConfig | None = None,
    ) -> None:
        self._graph_repo = graph_repo
        self._llm = llm
        self._config = config or GlobalSearchConfig()

    def query(self, question: str) -> QueryResult:
        t_start = time.perf_counter()
        total_tokens = 0

        # ── 1. Load community summaries ───────────────────────────────────────
        summaries = self._graph_repo.get_community_summaries(
            top_k=self._config.community_top_k
        )
        logger.info("Global search: loaded %d community summaries", len(summaries))

        if not summaries:
            logger.warning("Global search: no community summaries found — run build_graph.py first")
            return QueryResult(
                answer=(
                    "No community summaries available. "
                    "Please run scripts/build_graph.py to generate them."
                ),
                provenance=Provenance(),
                pipeline=self.PIPELINE_NAME,
                latency_ms=(time.perf_counter() - t_start) * 1000,
            )

        # ── 2. MAP phase — ask each community if it's relevant ────────────────
        # Each community summary gets its own LLM call (independently answerable).
        # IRRELEVANT responses are filtered before REDUCE to keep context small.
        partial_answers: list[str] = []
        used_community_indices: list[int] = []

        for idx, summary in enumerate(summaries):
            messages = [
                LLMMessage(role="system", content=_MAP_SYSTEM),
                LLMMessage(
                    role="user",
                    content=_MAP_USER.format(summary=summary, question=question),
                ),
            ]
            response = self._llm.complete(messages, temperature=0.0, max_tokens=256)
            total_tokens += response.input_tokens + response.output_tokens

            partial = response.text.strip()
            if partial.upper() != _IRRELEVANT and partial.upper() != _IRRELEVANT + ".":
                partial_answers.append(partial)
                used_community_indices.append(idx)
                logger.debug("Global search MAP: community %d relevant", idx)
            else:
                logger.debug("Global search MAP: community %d irrelevant", idx)

        logger.info(
            "Global search: %d / %d communities relevant",
            len(partial_answers), len(summaries),
        )

        # ── 3. Handle case where no communities are relevant ──────────────────
        if not partial_answers:
            return QueryResult(
                answer="I don't have enough information in the knowledge graph to answer that.",
                provenance=Provenance(community_ids=[]),
                pipeline=self.PIPELINE_NAME,
                latency_ms=(time.perf_counter() - t_start) * 1000,
                tokens_used=total_tokens,
            )

        # ── 4. REDUCE phase — synthesize partial answers into final answer ─────
        # Number each partial so the synthesizer can cross-reference them.
        partials_text = "\n\n".join(
            f"[{i+1}] {p}" for i, p in enumerate(partial_answers)
        )
        reduce_messages = [
            LLMMessage(role="system", content=_REDUCE_SYSTEM),
            LLMMessage(
                role="user",
                content=_REDUCE_USER.format(
                    partials=partials_text,
                    question=question,
                ),
            ),
        ]
        final_response = self._llm.complete(
            reduce_messages, temperature=0.2, max_tokens=768
        )
        total_tokens += final_response.input_tokens + final_response.output_tokens
        latency_ms = (time.perf_counter() - t_start) * 1000

        return QueryResult(
            answer=final_response.text.strip(),
            provenance=Provenance(
                community_ids=[str(i) for i in used_community_indices]
            ),
            pipeline=self.PIPELINE_NAME,
            latency_ms=round(latency_ms, 1),
            tokens_used=total_tokens,
            # context_chunks is empty for global search — no individual chunks used.
            # The "context" is community summaries, which are stored in provenance.
            context_chunks=partial_answers,
        )
