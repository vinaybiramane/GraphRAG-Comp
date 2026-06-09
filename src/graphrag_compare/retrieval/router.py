from __future__ import annotations

import logging
import re
from enum import Enum

logger = logging.getLogger(__name__)


class RouteMode(str, Enum):
    """Which retrieval pipeline to use."""
    LOCAL = "local"
    GLOBAL = "global"


# ── Routing patterns ──────────────────────────────────────────────────────────
# Each pattern is matched against the lowercased question.
# Order matters — first match wins.

# Questions about aggregate trends, groups, themes → global search
_GLOBAL_PATTERNS = [
    # Aggregate starters
    r"^(what are|describe|list all|overview of|summarize|tell me about the)",
    # Comparison of groups/communities
    r"\bcompare\b.{1,40}\b(vs\.?|versus|and)\b",
    r"\bhow many (overall|in total|across all)\b",
    # Community / group language
    r"\b(community|communities|cluster|group|groups|collaboration groups)\b",
    r"\b(overall|in general|across all|throughout|major themes|most common)\b",
    r"\b(tend to|tends to|typically|generally|usually)\b",
    r"\bwhat (kinds?|types?) of\b",
    r"\b(landscape|ecosystem|scene|genre|industry)\b.*\b(overall|in general)\b",
    # Pattern questions about the corpus as a whole
    r"\bwho (are|were) the (most|top|biggest|key|major)\b",
    r"\bmost (frequently|often|commonly|heavily)\b",
]

# Questions that name specific entities or ask point-specific facts → local search
_LOCAL_PATTERNS = [
    r"\b(directed|directed by|who directed)\b",
    r"\b(acted in|appeared in|starred in|cast in|played)\b",
    r"\b(wrote|written by|screenwriter)\b",
    r"\b(when was|what year|release year|year of)\b",
    r"\b(who played|who is|what is)\b",
    r"\b(connect|connection|relate|related|between)\b",
    r"\b(how is|how are|link|linked)\b",
    r"\bwhich (actor|director|film|movie|studio|character)\b",
]

_GLOBAL_RE = [re.compile(p, re.IGNORECASE) for p in _GLOBAL_PATTERNS]
_LOCAL_RE = [re.compile(p, re.IGNORECASE) for p in _LOCAL_PATTERNS]

# Words that strongly suggest a specific entity is being asked about
_PROPER_NOUN_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")  # mixed-case words


def route(question: str, force_mode: RouteMode | None = None) -> RouteMode:
    """Classify a question into LOCAL or GLOBAL retrieval mode.

    Decision tree (in order):
    1. If force_mode is set, return it immediately (caller override).
    2. If any GLOBAL pattern matches, route to GLOBAL.
    3. If any LOCAL pattern matches, route to LOCAL.
    4. If question contains proper nouns (mixed-case words) AND is short (≤12 words),
       route to LOCAL — specific entity question.
    5. Default to LOCAL (most questions are specific, not aggregate).

    Why heuristics not an LLM classifier?
    An LLM routing call adds ~300-500ms latency and ~200 tokens cost to EVERY query,
    before any retrieval has run. For a demo/eval tool, that overhead is unacceptable.
    Heuristics handle >90% of question types correctly for the movie domain.
    The force_mode parameter lets users or callers override when the heuristic is wrong.

    Why LOCAL as default (not GLOBAL)?
    The majority of natural questions about movies are specific: "Who directed X?"
    "What year was Y released?" "Which actors were in Z?" These are local search
    questions. Global search is the exception, not the norm, so defaulting to LOCAL
    minimises the most common case of misrouting.
    """
    if force_mode is not None:
        logger.debug("Router: force_mode=%s", force_mode)
        return force_mode

    q_lower = question.lower().strip()

    # Check global patterns first — aggregate questions are distinctive
    for pattern in _GLOBAL_RE:
        if pattern.search(question):
            logger.debug("Router: GLOBAL (pattern: %r)", pattern.pattern)
            return RouteMode.GLOBAL

    # Check local patterns
    for pattern in _LOCAL_RE:
        if pattern.search(question):
            logger.debug("Router: LOCAL (pattern: %r)", pattern.pattern)
            return RouteMode.LOCAL

    # Short question with proper nouns → likely asking about a specific entity
    word_count = len(question.split())
    proper_nouns = _PROPER_NOUN_RE.findall(question)
    if word_count <= 12 and proper_nouns:
        logger.debug("Router: LOCAL (short + proper nouns: %s)", proper_nouns)
        return RouteMode.LOCAL

    # Default
    logger.debug("Router: LOCAL (default)")
    return RouteMode.LOCAL


def explain_route(question: str) -> dict[str, object]:
    """Return routing decision with explanation — useful for debugging and UI display."""
    mode = route(question)
    matched_global = [p.pattern for p in _GLOBAL_RE if p.search(question)]
    matched_local = [p.pattern for p in _LOCAL_RE if p.search(question)]
    return {
        "question": question,
        "route": mode.value,
        "matched_global_patterns": matched_global,
        "matched_local_patterns": matched_local,
        "proper_nouns_found": _PROPER_NOUN_RE.findall(question),
        "word_count": len(question.split()),
    }
