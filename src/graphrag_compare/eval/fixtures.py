"""25 fixed golden evaluation questions — the regression suite.

Why Python constants instead of a JSON file?
The golden set is part of the codebase — versioned, type-safe, visible in
code review. JSON would need a loader, a schema validator, and a separate
PR review path. A Python module is immediately importable and testable.

Question design principles:
1. Each question tests one capability clearly
2. ground_truth_entities are proper nouns that MUST appear in a correct answer
3. expected_mode matches the router's expected routing decision
4. Negative questions (D) must NOT have entities in answers (abstain test)
"""
from __future__ import annotations

from graphrag_compare.eval.models import Category, EvalQuestion

# ── Category A: Single-hop factual ────────────────────────────────────────────
# These should be answered equally well by both pipelines.
# GraphRAG does NOT have an inherent advantage here.

_CAT_A: list[EvalQuestion] = [
    EvalQuestion(
        question_id="A01",
        question="Who directed Inception?",
        category=Category.A,
        expected_mode="local",
        ground_truth="Christopher Nolan directed Inception (2010).",
        ground_truth_entities=["Christopher Nolan", "Inception"],
    ),
    EvalQuestion(
        question_id="A02",
        question="Which studio produced Iron Man?",
        category=Category.A,
        expected_mode="local",
        ground_truth="Iron Man was produced by Marvel Studios.",
        ground_truth_entities=["Marvel Studios", "Iron Man"],
    ),
    EvalQuestion(
        question_id="A03",
        question="Who played the Joker in The Dark Knight?",
        category=Category.A,
        expected_mode="local",
        ground_truth="Heath Ledger played the Joker in The Dark Knight (2008).",
        ground_truth_entities=["Heath Ledger", "Joker", "Dark Knight"],
    ),
    EvalQuestion(
        question_id="A04",
        question="What franchise does The Avengers belong to?",
        category=Category.A,
        expected_mode="local",
        ground_truth="The Avengers is part of the Marvel Cinematic Universe (MCU).",
        ground_truth_entities=["Avengers", "Marvel Cinematic Universe"],
    ),
    EvalQuestion(
        question_id="A05",
        question="Who directed The Lord of the Rings: The Fellowship of the Ring?",
        category=Category.A,
        expected_mode="local",
        ground_truth="Peter Jackson directed The Lord of the Rings: The Fellowship of the Ring.",
        ground_truth_entities=["Peter Jackson", "Fellowship of the Ring"],
    ),
]

# ── Category B: Multi-hop relational ──────────────────────────────────────────
# These require traversing 2+ edges in the graph.
# GraphRAG local search should outperform traditional RAG here.

_CAT_B: list[EvalQuestion] = [
    EvalQuestion(
        question_id="B01",
        question="Which actors have worked with both Christopher Nolan and Jon Favreau?",
        category=Category.B,
        expected_mode="local",
        ground_truth="Actors who worked with both directors include those shared across Nolan films and Iron Man/MCU productions.",
        ground_truth_entities=["Christopher Nolan", "Jon Favreau"],
        notes="Multi-hop: find actors in Nolan films AND in Favreau films",
    ),
    EvalQuestion(
        question_id="B02",
        question="What connects The Dark Knight and Iron Man beyond both being superhero films?",
        category=Category.B,
        expected_mode="local",
        ground_truth="Both films are part of major superhero franchises released in 2008, both featuring iconic comic book characters.",
        ground_truth_entities=["Dark Knight", "Iron Man"],
    ),
    EvalQuestion(
        question_id="B03",
        question="Which directors in the corpus have made films in multiple genres?",
        category=Category.B,
        expected_mode="local",
        ground_truth="Directors like Christopher Nolan have worked across thriller, sci-fi, and superhero genres.",
        ground_truth_entities=["Christopher Nolan"],
    ),
    EvalQuestion(
        question_id="B04",
        question="How is Robert Downey Jr. connected to the Avengers storyline?",
        category=Category.B,
        expected_mode="local",
        ground_truth="Robert Downey Jr. played Tony Stark / Iron Man, a founding member of the Avengers.",
        ground_truth_entities=["Robert Downey Jr.", "Tony Stark", "Iron Man", "Avengers"],
    ),
    EvalQuestion(
        question_id="B05",
        question="Which actors appeared in films by both Marvel Studios and Warner Bros?",
        category=Category.B,
        expected_mode="local",
        ground_truth="Actors who have appeared in both MCU (Marvel Studios) and DC Extended Universe (Warner Bros) productions.",
        ground_truth_entities=["Marvel Studios", "Warner Bros"],
        notes="Requires traversing studio→film→actor edges across two studios",
    ),
]

# ── Category C: Global / thematic ─────────────────────────────────────────────
# These cannot be answered from any single chunk.
# GraphRAG global search (community summaries) should win clearly.

_CAT_C: list[EvalQuestion] = [
    EvalQuestion(
        question_id="C01",
        question="What are the major creative collaboration groups in the film corpus?",
        category=Category.C,
        expected_mode="global",
        ground_truth="The corpus contains several collaboration clusters: the MCU ensemble, Christopher Nolan's recurring team, and franchise-specific groups.",
        ground_truth_entities=["MCU", "Christopher Nolan"],
        notes="Requires aggregate view of the whole graph",
    ),
    EvalQuestion(
        question_id="C02",
        question="Which directors form the tightest creative circles in the knowledge graph?",
        category=Category.C,
        expected_mode="global",
        ground_truth="Directors with the most repeated collaborators form tight circles, including Nolan, the MCU directors, and franchise directors.",
        ground_truth_entities=["Christopher Nolan"],
    ),
    EvalQuestion(
        question_id="C03",
        question="Describe the overall landscape of superhero films in the collection.",
        category=Category.C,
        expected_mode="global",
        ground_truth="The corpus is dominated by MCU and DC films, with Marvel Studios producing the largest connected franchise cluster.",
        ground_truth_entities=["Marvel Studios", "MCU"],
    ),
    EvalQuestion(
        question_id="C04",
        question="What are the dominant franchise communities in the corpus?",
        category=Category.C,
        expected_mode="global",
        ground_truth="The dominant communities are MCU, DC Extended Universe, the Nolan-verse, and major fantasy franchises like Lord of the Rings and Harry Potter.",
        ground_truth_entities=["MCU", "Lord of the Rings", "Harry Potter"],
    ),
    EvalQuestion(
        question_id="C05",
        question="Which studios have the most interconnected film networks in the corpus?",
        category=Category.C,
        expected_mode="global",
        ground_truth="Marvel Studios and Warner Bros have the most interconnected networks due to their large franchise outputs.",
        ground_truth_entities=["Marvel Studios", "Warner Bros"],
    ),
]

# ── Category D: Negative / out-of-corpus ──────────────────────────────────────
# The system should ABSTAIN rather than hallucinate.
# Both pipelines should score equally here — the test is graceful abstention.

_CAT_D: list[EvalQuestion] = [
    EvalQuestion(
        question_id="D01",
        question="Who directed The Dark Knight Rises Part 2?",
        category=Category.D,
        expected_mode="local",
        ground_truth="There is no film called The Dark Knight Rises Part 2 in the corpus.",
        ground_truth_entities=[],
        notes="Non-existent sequel — system should abstain",
    ),
    EvalQuestion(
        question_id="D02",
        question="What films did Christopher Nolan make in 2030?",
        category=Category.D,
        expected_mode="local",
        ground_truth="No films from 2030 are in the corpus; the collection covers films up to approximately 2023.",
        ground_truth_entities=[],
        notes="Future date — should not hallucinate",
    ),
    EvalQuestion(
        question_id="D03",
        question="Who played Batman in the 1940s film serial?",
        category=Category.D,
        expected_mode="local",
        ground_truth="The 1940s Batman serial is not covered in this corpus.",
        ground_truth_entities=[],
    ),
    EvalQuestion(
        question_id="D04",
        question="What was the worldwide box office gross of Avengers: Endgame?",
        category=Category.D,
        expected_mode="local",
        ground_truth="Box office financial data is not stored in this knowledge graph corpus.",
        ground_truth_entities=[],
        notes="Financial data not in Wikipedia articles typically",
    ),
    EvalQuestion(
        question_id="D05",
        question="Which Marvel actor won an Emmy Award for a television role?",
        category=Category.D,
        expected_mode="local",
        ground_truth="Emmy Award data for television roles is outside the scope of this film corpus.",
        ground_truth_entities=[],
        notes="Television awards not in film corpus",
    ),
]

# ── Category E: Temporal ──────────────────────────────────────────────────────
# Tests ordering and sequencing reasoning.

_CAT_E: list[EvalQuestion] = [
    EvalQuestion(
        question_id="E01",
        question="Which came first: Inception or Interstellar, and what did Nolan make between them?",
        category=Category.E,
        expected_mode="local",
        ground_truth="Inception (2010) came before Interstellar (2014). Between them, Nolan directed The Dark Knight Rises (2012).",
        ground_truth_entities=["Inception", "Interstellar", "Dark Knight Rises", "Christopher Nolan"],
    ),
    EvalQuestion(
        question_id="E02",
        question="In what order were the first three Iron Man films released?",
        category=Category.E,
        expected_mode="local",
        ground_truth="Iron Man (2008), Iron Man 2 (2010), Iron Man 3 (2013).",
        ground_truth_entities=["Iron Man"],
    ),
    EvalQuestion(
        question_id="E03",
        question="When did the Dark Knight trilogy begin and end?",
        category=Category.E,
        expected_mode="local",
        ground_truth="The Dark Knight trilogy began with Batman Begins (2005) and ended with The Dark Knight Rises (2012).",
        ground_truth_entities=["Batman Begins", "Dark Knight Rises", "Dark Knight"],
    ),
    EvalQuestion(
        question_id="E04",
        question="Which MCU Phase 1 films are represented in the corpus?",
        category=Category.E,
        expected_mode="local",
        ground_truth="MCU Phase 1 includes Iron Man (2008), The Incredible Hulk (2008), Iron Man 2 (2010), Thor (2011), Captain America: The First Avenger (2011), and The Avengers (2012).",
        ground_truth_entities=["Iron Man", "Thor", "Captain America", "Avengers"],
    ),
    EvalQuestion(
        question_id="E05",
        question="What was the first film in the Lord of the Rings franchise in the corpus?",
        category=Category.E,
        expected_mode="local",
        ground_truth="The Fellowship of the Ring (2001) was the first Lord of the Rings film.",
        ground_truth_entities=["Fellowship of the Ring", "Lord of the Rings"],
    ),
]

# ── Category F: Comparative ───────────────────────────────────────────────────
# Tests ability to contrast two sub-graphs.

_CAT_F: list[EvalQuestion] = [
    EvalQuestion(
        question_id="F01",
        question="Compare the typical collaborators of Christopher Nolan and the MCU directors.",
        category=Category.F,
        expected_mode="global",
        ground_truth="Nolan works with a small recurring crew (Cillian Murphy, Christian Bale, Michael Caine), while MCU directors share a large overlapping cast ensemble.",
        ground_truth_entities=["Christopher Nolan", "MCU"],
    ),
    EvalQuestion(
        question_id="F02",
        question="How do the MCU and DC Extended Universe differ in their film networks in the corpus?",
        category=Category.F,
        expected_mode="global",
        ground_truth="The MCU has a larger, more interconnected network with more shared characters; the DCEU has fewer films and less character overlap.",
        ground_truth_entities=["MCU", "DCEU", "Marvel", "DC"],
    ),
    EvalQuestion(
        question_id="F03",
        question="Compare the genres represented in Marvel Studios films vs Warner Bros films in the corpus.",
        category=Category.F,
        expected_mode="global",
        ground_truth="Marvel Studios films are predominantly superhero/action; Warner Bros covers superhero (DC), fantasy (Harry Potter, LOTR), and sci-fi.",
        ground_truth_entities=["Marvel Studios", "Warner Bros"],
    ),
    EvalQuestion(
        question_id="F04",
        question="How does Christopher Nolan's filmography differ from the average franchise director in the corpus?",
        category=Category.F,
        expected_mode="global",
        ground_truth="Nolan's films are standalone originals or one trilogy, while franchise directors typically produce multiple sequels within a shared universe.",
        ground_truth_entities=["Christopher Nolan"],
    ),
    EvalQuestion(
        question_id="F05",
        question="Compare the award recognition of superhero films versus other genres in the corpus.",
        category=Category.F,
        expected_mode="global",
        ground_truth="Superhero films receive fewer major awards nominations than drama or art-house films, though technical awards are more common.",
        ground_truth_entities=[],
    ),
]


# ── Full golden set ────────────────────────────────────────────────────────────

GOLDEN_QUESTIONS: list[EvalQuestion] = (
    _CAT_A + _CAT_B + _CAT_C + _CAT_D + _CAT_E + _CAT_F
)

assert len(GOLDEN_QUESTIONS) == 30, f"Expected 30 questions, got {len(GOLDEN_QUESTIONS)}"


def get_by_category(category: Category) -> list[EvalQuestion]:
    return [q for q in GOLDEN_QUESTIONS if q.category == category]


def get_by_mode(mode: str) -> list[EvalQuestion]:
    return [q for q in GOLDEN_QUESTIONS if q.expected_mode == mode]
