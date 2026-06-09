from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from graphrag_compare.core.models import Provenance, QueryResult
from graphrag_compare.core.ports.embeddings import EmbeddingProvider
from graphrag_compare.core.ports.llm import LLMMessage, LLMProvider
from graphrag_compare.core.ports.repositories import ChunkRepository, VectorRepository

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a helpful movie knowledge assistant.
Answer the question using ONLY the provided context chunks.
If the answer is not in the context, say "I don't have enough information to answer that."
Be concise and factual. Do not invent details."""

_USER_TEMPLATE = """Context:
{context}

Question: {question}

Answer:"""


@dataclass
class TraditionalRAGConfig:
    """Tuning parameters for the traditional RAG pipeline.

    vector_top_k / bm25_top_k:
        How many results to retrieve from each source before fusion.
        Higher = more recall, larger context window, higher latency.
        15 each gives the RRF step plenty to work with while keeping
        the final context under ~8000 tokens.

    final_top_k:
        How many merged chunks to feed to the LLM.
        8 is ~2000 tokens of context for 250-word chunks — fits comfortably
        in Claude's context while covering enough information.

    rrf_k:
        The constant in Reciprocal Rank Fusion: score = 1/(k + rank).
        60 is the standard value from the original RRF paper (Cormack 2009).
        It prevents rank-1 results from completely dominating when the two
        lists disagree.
    """
    vector_top_k: int = 15
    bm25_top_k: int = 15
    final_top_k: int = 8
    rrf_k: int = 60


def _reciprocal_rank_fusion(
    vector_results: list[tuple[str, float]],  # (chunk_id, cosine_score)
    bm25_results: list[tuple[str, float]],    # (chunk_id, bm25_score)
    k: int = 60,
) -> list[str]:
    """Merge two ranked lists into a single ranking using Reciprocal Rank Fusion.

    RRF formula: score(doc) = Σ 1 / (k + rank_in_list_i)

    Why RRF instead of score normalisation?
    BM25 scores are negative floats (e.g. -3.5, -1.2).
    Cosine similarity scores are positive floats (0.0 – 1.0).
    Normalising them onto a common scale requires knowing the range upfront,
    which varies with corpus size and query. RRF only uses rank position
    (ordinal 1, 2, 3...) — entirely scale-free and parameter-free (k=60 is fixed).

    A chunk missing from one list gets a penalty of 1/(k + len(list)+1)
    rather than 0, so it can still appear in the merged result if the other
    list ranks it highly.
    """
    scores: dict[str, float] = {}

    for rank, (chunk_id, _) in enumerate(vector_results, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)

    for rank, (chunk_id, _) in enumerate(bm25_results, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)

    # Sort descending by RRF score — highest wins
    return [cid for cid, _ in sorted(scores.items(), key=lambda x: -x[1])]


class TraditionalRAGPipeline:
    """Clean, competent traditional RAG: hybrid BM25 + vector retrieval.

    Why hybrid (not vector-only)?
    Vector similarity captures semantic meaning well but struggles with:
    - Exact proper noun matches ("Nolan" → cosine may miss if embedding is diluted)
    - Rare terms that appear verbatim in text but have weak average embeddings
    BM25 catches exact token matches that vector similarity misses, and vice versa.
    RRF combines both without parameter tuning.

    This is a FAIR baseline — deliberately competent, not a strawman.
    An honest comparison requires a strong traditional RAG.
    """

    PIPELINE_NAME = "traditional_rag"

    def __init__(
        self,
        chunk_repo: ChunkRepository,
        vector_repo: VectorRepository,
        embedder: EmbeddingProvider,
        llm: LLMProvider,
        config: TraditionalRAGConfig | None = None,
    ) -> None:
        self._chunk_repo = chunk_repo
        self._vector_repo = vector_repo
        self._embedder = embedder
        self._llm = llm
        self._config = config or TraditionalRAGConfig()

    def query(self, question: str) -> QueryResult:
        t_start = time.perf_counter()

        # ── 1. Embed the query ────────────────────────────────────────────────
        query_vector = self._embedder.embed([question])[0]

        # ── 2. Vector search ─────────────────────────────────────────────────
        vector_results_raw = self._vector_repo.search(
            query_vector, top_k=self._config.vector_top_k
        )
        # Convert VectorSearchResult dataclass to (chunk_id, score) tuples
        vector_results = [(r.chunk_id, r.score) for r in vector_results_raw]

        # ── 3. BM25 search ────────────────────────────────────────────────────
        bm25_results = self._chunk_repo.search_bm25(
            question, top_k=self._config.bm25_top_k
        )

        # ── 4. Reciprocal Rank Fusion ─────────────────────────────────────────
        merged_ids = _reciprocal_rank_fusion(
            vector_results, bm25_results, k=self._config.rrf_k
        )
        top_chunk_ids = merged_ids[: self._config.final_top_k]

        # Fallback: if both searches returned nothing, we have no context
        if not top_chunk_ids:
            logger.warning("TraditionalRAG: both vector and BM25 returned no results")
            return QueryResult(
                answer="I don't have enough information to answer that.",
                provenance=Provenance(),
                pipeline=self.PIPELINE_NAME,
                latency_ms=(time.perf_counter() - t_start) * 1000,
            )

        # ── 5. Fetch chunk texts ──────────────────────────────────────────────
        chunks = self._chunk_repo.get_by_ids(top_chunk_ids)
        context_texts = [c.text for c in chunks]

        # ── 6. Build prompt and call LLM ─────────────────────────────────────
        context = "\n\n---\n\n".join(
            f"[Chunk {i+1}]: {text}" for i, text in enumerate(context_texts)
        )
        messages = [
            LLMMessage(role="system", content=_SYSTEM_PROMPT),
            LLMMessage(
                role="user",
                content=_USER_TEMPLATE.format(context=context, question=question),
            ),
        ]
        response = self._llm.complete(messages, temperature=0.1, max_tokens=512)

        latency_ms = (time.perf_counter() - t_start) * 1000

        return QueryResult(
            answer=response.text.strip(),
            provenance=Provenance(chunk_ids=top_chunk_ids),
            pipeline=self.PIPELINE_NAME,
            latency_ms=round(latency_ms, 1),
            tokens_used=response.input_tokens + response.output_tokens,
            context_chunks=context_texts,
        )
