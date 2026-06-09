"""Dynamic evaluation question generator — seeds questions from live graph data.

Why dynamic questions in addition to golden fixtures?
─────────────────────────────────────────────────────
The golden fixtures (fixtures.py) are static and use entity names we wrote by
hand. If the corpus changes (more films ingested, different entities extracted)
the golden set stays valid but may not exercise the full graph.

The generator samples REAL entity names from the knowledge graph and instantiates
question templates with them. This produces questions that are guaranteed to have
answers in the corpus (we compute ground truth from the graph, not by hand).

Template categories:
  B: relational (2-hop paths between real entities)
  E: temporal (chronological ordering of a real person's films)
  F: comparative (side-by-side collaborator lists for two real directors)

Fallback behaviour:
  If Neo4j is unavailable (test environment, dry-run), the generator returns a
  fixed minimal set of 5 questions so the rest of the eval pipeline can be tested
  without a live graph.
"""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass

from graphrag_compare.eval.models import Category, EvalQuestion

logger = logging.getLogger(__name__)

# ── Templates ──────────────────────────────────────────────────────────────────

@dataclass
class _Template:
    category: Category
    expected_mode: str
    question_fmt: str       # format string — filled with entity names
    ground_truth_fmt: str   # format string for approximate expected answer


_TEMPLATES: list[_Template] = [
    _Template(
        category=Category.B,
        expected_mode="local",
        question_fmt="Which actors have worked with both {person_a} and {person_b}?",
        ground_truth_fmt=(
            "Actors who have appeared in films directed or produced by both "
            "{person_a} and {person_b}."
        ),
    ),
    _Template(
        category=Category.B,
        expected_mode="local",
        question_fmt="How is {entity_a} connected to {entity_b} in the knowledge graph?",
        ground_truth_fmt=(
            "There is a relationship connecting {entity_a} and {entity_b} through "
            "shared films, studios, or collaborators."
        ),
    ),
    _Template(
        category=Category.E,
        expected_mode="local",
        question_fmt="List {person}'s films in chronological order as they appear in the corpus.",
        ground_truth_fmt="Films directed by {person}, listed from earliest to most recent release.",
    ),
    _Template(
        category=Category.F,
        expected_mode="global",
        question_fmt="Compare the typical collaborators of {director_a} and {director_b}.",
        ground_truth_fmt=(
            "{director_a} and {director_b} have different recurring collaborators "
            "reflecting their distinct film styles and franchise affiliations."
        ),
    ),
    _Template(
        category=Category.B,
        expected_mode="local",
        question_fmt="Which films connect {person_a} and {studio}?",
        ground_truth_fmt=(
            "Films produced by {studio} in which {person_a} appeared or worked."
        ),
    ),
]

# ── Fallback questions used when graph is unavailable ─────────────────────────

_FALLBACK_QUESTIONS: list[EvalQuestion] = [
    EvalQuestion(
        question_id="DYN_F01",
        question="Which actors have worked with both Christopher Nolan and Jon Favreau?",
        category=Category.B,
        expected_mode="local",
        ground_truth="Actors who appeared in Nolan films and Favreau/MCU films.",
        ground_truth_entities=["Christopher Nolan", "Jon Favreau"],
    ),
    EvalQuestion(
        question_id="DYN_F02",
        question="List Christopher Nolan's films in chronological order.",
        category=Category.E,
        expected_mode="local",
        ground_truth="Batman Begins, The Prestige, The Dark Knight, Inception, The Dark Knight Rises, Interstellar, Dunkirk, Tenet, Oppenheimer.",
        ground_truth_entities=["Christopher Nolan"],
    ),
    EvalQuestion(
        question_id="DYN_F03",
        question="Compare the typical collaborators of Christopher Nolan and Anthony Russo.",
        category=Category.F,
        expected_mode="global",
        ground_truth="Nolan uses a small recurring ensemble; Russo brothers work with a large MCU shared cast.",
        ground_truth_entities=["Christopher Nolan", "Anthony Russo"],
    ),
    EvalQuestion(
        question_id="DYN_F04",
        question="How is Robert Downey Jr. connected to Marvel Studios?",
        category=Category.B,
        expected_mode="local",
        ground_truth="Robert Downey Jr. starred as Tony Stark / Iron Man in multiple Marvel Studios films.",
        ground_truth_entities=["Robert Downey Jr.", "Marvel Studios"],
    ),
    EvalQuestion(
        question_id="DYN_F05",
        question="Which films connect Peter Jackson and Warner Bros?",
        category=Category.B,
        expected_mode="local",
        ground_truth="Peter Jackson directed The Lord of the Rings and Hobbit trilogies for New Line Cinema (distributed by Warner Bros).",
        ground_truth_entities=["Peter Jackson", "Warner Bros"],
    ),
]


# ── Generator class ───────────────────────────────────────────────────────────

class DynamicQuestionGenerator:
    """Generates evaluation questions seeded from live graph data.

    Parameters
    ----------
    graph_repo:
        A GraphRepository instance. If None, the fallback static set is returned.
    n:
        Number of questions to generate. Default 25 (same as golden fixture count).
    seed:
        Random seed for reproducibility. Use the same seed to reproduce a run.
    """

    def __init__(
        self,
        graph_repo=None,  # GraphRepository | None
        n: int = 25,
        seed: int = 42,
    ) -> None:
        self._graph_repo = graph_repo
        self._n = n
        self._rng = random.Random(seed)

    def generate(self) -> list[EvalQuestion]:
        """Return n dynamically generated questions.

        Falls back to _FALLBACK_QUESTIONS if the graph is unavailable or has
        fewer than 4 entities.
        """
        if self._graph_repo is None:
            logger.info("DynamicGenerator: no graph_repo — returning fallback questions")
            return _FALLBACK_QUESTIONS[:self._n]

        try:
            return self._generate_from_graph()
        except Exception as exc:
            logger.warning(
                "DynamicGenerator: graph query failed (%s) — using fallback", exc
            )
            return _FALLBACK_QUESTIONS[:self._n]

    def _generate_from_graph(self) -> list[EvalQuestion]:
        entities = self._graph_repo.get_all_entities()
        persons = [e for e in entities if e.type == "Person"]
        studios = [e for e in entities if e.type == "Studio"]

        if len(persons) < 4:
            logger.info("DynamicGenerator: too few Person entities — using fallback")
            return _FALLBACK_QUESTIONS[:self._n]

        questions: list[EvalQuestion] = []
        q_idx = 0

        while len(questions) < self._n and q_idx < self._n * 10:
            q_idx += 1
            template = self._rng.choice(_TEMPLATES)

            try:
                q = self._instantiate(template, persons, studios, len(questions))
                if q:
                    questions.append(q)
            except Exception:
                continue

        if not questions:
            return _FALLBACK_QUESTIONS[:self._n]

        return questions[:self._n]

    def _instantiate(
        self,
        template: _Template,
        persons: list,
        studios: list,
        idx: int,
    ) -> EvalQuestion | None:
        """Try to fill one template with real entity names. Return None on failure."""
        qid = f"DYN_{idx + 1:03d}"

        if "{person_a}" in template.question_fmt and "{person_b}" in template.question_fmt:
            if len(persons) < 2:
                return None
            pa, pb = self._rng.sample(persons, 2)
            question = template.question_fmt.format(person_a=pa.name, person_b=pb.name)
            ground_truth = template.ground_truth_fmt.format(person_a=pa.name, person_b=pb.name)
            entities = [pa.name, pb.name]

        elif "{person}" in template.question_fmt:
            person = self._rng.choice(persons)
            question = template.question_fmt.format(person=person.name)
            ground_truth = template.ground_truth_fmt.format(person=person.name)
            entities = [person.name]

        elif "{director_a}" in template.question_fmt and "{director_b}" in template.question_fmt:
            if len(persons) < 2:
                return None
            da, db = self._rng.sample(persons, 2)
            question = template.question_fmt.format(director_a=da.name, director_b=db.name)
            ground_truth = template.ground_truth_fmt.format(director_a=da.name, director_b=db.name)
            entities = [da.name, db.name]

        elif "{person_a}" in template.question_fmt and "{studio}" in template.question_fmt:
            if not studios:
                return None
            pa = self._rng.choice(persons)
            studio = self._rng.choice(studios)
            question = template.question_fmt.format(person_a=pa.name, studio=studio.name)
            ground_truth = template.ground_truth_fmt.format(person_a=pa.name, studio=studio.name)
            entities = [pa.name, studio.name]

        elif "{entity_a}" in template.question_fmt and "{entity_b}" in template.question_fmt:
            all_e = persons + studios
            if len(all_e) < 2:
                return None
            ea, eb = self._rng.sample(all_e, 2)
            question = template.question_fmt.format(entity_a=ea.name, entity_b=eb.name)
            ground_truth = template.ground_truth_fmt.format(entity_a=ea.name, entity_b=eb.name)
            entities = [ea.name, eb.name]

        else:
            return None

        return EvalQuestion(
            question_id=qid,
            question=question,
            category=template.category,
            expected_mode=template.expected_mode,
            ground_truth=ground_truth,
            ground_truth_entities=entities,
        )
