"""LLM-as-judge for faithfulness and relevance scoring.

Why LLM judge instead of BLEU/ROUGE?
─────────────────────────────────────
BLEU and ROUGE measure surface n-gram overlap. A correct paraphrase ("Nolan helmed
Inception" vs "Nolan directed Inception") scores near-zero on ROUGE. An LLM judge
evaluates semantic equivalence — which is what we actually care about for QA.

Why 1-5 integer ratings?
────────────────────────
Asking the LLM for a single integer is much more reliable than asking for a float.
We convert 1-5 to 0.0-1.0 by dividing by 5. This gives us:
    1 → 0.20  (very poor)
    2 → 0.40  (poor)
    3 → 0.60  (acceptable)
    4 → 0.80  (good)
    5 → 1.00  (excellent)

Parsing robustness:
───────────────────
The judge prompt ends with a strict format instruction. But LLMs still occasionally
produce markdown ("**SCORE: 4**") or prose ("I would rate this a 4 out of 5").
The parser uses regex to extract the first digit 1-5 from the SCORE line, and falls
back to scanning the whole response if the structured line is missing.
If no digit is found, we return 0.6 (neutral middle — we don't penalise for parser
failures, just mark reasoning as "parse_error").
"""
from __future__ import annotations

import logging
import re

from graphrag_compare.core.models import QueryResult
from graphrag_compare.core.ports.llm import LLMMessage, LLMProvider
from graphrag_compare.eval.models import EvalQuestion, JudgeScore

logger = logging.getLogger(__name__)

# ── Prompt templates ──────────────────────────────────────────────────────────

_FAITHFULNESS_PROMPT = """\
You are an evaluation judge for a RAG (Retrieval-Augmented Generation) system.

Your task: rate how FAITHFUL the answer is to the provided context chunks.

QUESTION:
{question}

CONTEXT CHUNKS (what the system was given to answer from):
{context}

ANSWER (what the system produced):
{answer}

Faithfulness scale:
1 = The answer makes claims not supported by any context chunk (hallucination).
2 = Most claims are not supported; a few incidental facts are present in context.
3 = Some claims are grounded in context; others are not.
4 = Most claims are grounded in context; minor unsupported additions.
5 = Every claim in the answer is fully supported by the context chunks.

Respond in EXACTLY this format (no other text):
SCORE: <integer 1-5>
REASON: <one sentence explaining your rating>
"""

_RELEVANCE_PROMPT = """\
You are an evaluation judge for a QA system.

Your task: rate how RELEVANT and COMPLETE the answer is for the question.

QUESTION:
{question}

ANSWER:
{answer}

Relevance scale:
1 = The answer completely ignores the question or is about something else entirely.
2 = The answer touches the topic but misses the core of what was asked.
3 = The answer partially addresses the question but is incomplete or vague.
4 = The answer addresses the question well; minor gaps or tangents present.
5 = The answer directly and completely addresses the question.

Respond in EXACTLY this format (no other text):
SCORE: <integer 1-5>
REASON: <one sentence explaining your rating>
"""

# ── Score parsing ─────────────────────────────────────────────────────────────

_SCORE_RE = re.compile(r"SCORE:\s*([1-5])", re.IGNORECASE)
_REASON_RE = re.compile(r"REASON:\s*(.+)", re.IGNORECASE)
_FALLBACK_DIGIT_RE = re.compile(r"\b([1-5])\b")

_PARSE_FAILURE_SCORE = 0.6  # neutral — don't punish for LLM formatting glitches


def _parse_score_and_reason(response_text: str) -> tuple[float, str]:
    """Extract (normalised_score, reason) from an LLM judge response.

    Strategy:
    1. Look for explicit "SCORE: N" line.
    2. If missing, scan for any standalone digit 1-5.
    3. If still nothing, return neutral fallback.
    """
    score_match = _SCORE_RE.search(response_text)
    if score_match:
        raw = int(score_match.group(1))
    else:
        # Fallback: find any standalone 1-5 digit
        fb = _FALLBACK_DIGIT_RE.search(response_text)
        if fb:
            raw = int(fb.group(1))
            logger.debug("Judge: used fallback digit extraction (raw=%d)", raw)
        else:
            logger.warning("Judge: could not parse score from response: %r", response_text[:200])
            return _PARSE_FAILURE_SCORE, "parse_error"

    reason_match = _REASON_RE.search(response_text)
    reason = reason_match.group(1).strip() if reason_match else ""

    return raw / 5.0, reason


# ── Judge class ───────────────────────────────────────────────────────────────

class LLMJudge:
    """Scores a (question, query_result) pair on faithfulness and relevance.

    Usage:
        judge = LLMJudge(llm=my_llm)
        score = judge.score(question, query_result)
        print(score.faithfulness, score.relevance)

    Both metrics are independent LLM calls so they don't influence each other.
    In production the two calls can be parallelised, but we keep it sequential
    here for simplicity (the eval is not latency-sensitive).
    """

    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    def score(
        self,
        question: EvalQuestion,
        query_result: QueryResult,
    ) -> JudgeScore:
        """Return faithfulness + relevance scores for one (question, answer) pair."""
        context_text = self._format_context(query_result.context_chunks)

        faithfulness, f_reason = self._score_faithfulness(
            question=question.question,
            answer=query_result.answer,
            context=context_text,
        )
        relevance, r_reason = self._score_relevance(
            question=question.question,
            answer=query_result.answer,
        )

        # Combine reasons into a single string for storage / display
        combined_reason = f"F: {f_reason} | R: {r_reason}" if f_reason or r_reason else ""

        logger.debug(
            "Judge [%s] faithfulness=%.2f relevance=%.2f pipeline=%s",
            question.question_id,
            faithfulness,
            relevance,
            query_result.pipeline,
        )

        return JudgeScore(
            faithfulness=faithfulness,
            relevance=relevance,
            reasoning=combined_reason,
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _score_faithfulness(
        self, question: str, answer: str, context: str
    ) -> tuple[float, str]:
        prompt = _FAITHFULNESS_PROMPT.format(
            question=question,
            context=context,
            answer=answer,
        )
        response = self._llm.complete(
            [LLMMessage(role="user", content=prompt)],
            temperature=0.0,
            max_tokens=128,
        )
        return _parse_score_and_reason(response.text)

    def _score_relevance(
        self, question: str, answer: str
    ) -> tuple[float, str]:
        prompt = _RELEVANCE_PROMPT.format(
            question=question,
            answer=answer,
        )
        response = self._llm.complete(
            [LLMMessage(role="user", content=prompt)],
            temperature=0.0,
            max_tokens=128,
        )
        return _parse_score_and_reason(response.text)

    @staticmethod
    def _format_context(chunks: list[str]) -> str:
        """Render context chunks as a numbered list for the prompt."""
        if not chunks:
            return "(no context chunks provided)"
        return "\n\n".join(
            f"[Chunk {i + 1}]\n{chunk}" for i, chunk in enumerate(chunks)
        )
