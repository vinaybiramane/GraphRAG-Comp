"""Tests for /eval/runs endpoints."""
import uuid

import pytest

from graphrag_compare.core.models import Provenance, QueryResult
from graphrag_compare.eval.models import Category, EvalQuestion, EvalResult, JudgeScore


# ── Helpers to pre-seed eval results ─────────────────────────────────────────

def _seed_result(client, run_id: str = "test-run-001", pipeline: str = "traditional_rag"):
    """Directly write an EvalResult to the test DB via a fresh thread-local connection.

    We open a NEW connection to the same SQLite file rather than reusing
    container._conn. SQLite connections have thread affinity — the container
    connection was created inside the ASGI lifespan thread (via TestClient's
    internal thread pool), while test code runs in the main pytest thread.
    Opening a fresh connection avoids the "SQLite objects created in a thread"
    ProgrammingError.
    """
    from graphrag_compare.adapters.persistence.sqlite.connection import connect
    from graphrag_compare.adapters.persistence.sqlite.eval import SQLiteEvalRepository
    app = client.app
    db_path = app.state.settings.sqlite_path
    conn = connect(db_path)
    repo = SQLiteEvalRepository(conn)

    result = EvalResult.create(
        run_id=run_id,
        question=EvalQuestion(
            question_id="A01",
            question="Who directed Inception?",
            category=Category.A,
            expected_mode="local",
            ground_truth="Christopher Nolan.",
            ground_truth_entities=["Christopher Nolan"],
        ),
        query_result=QueryResult(
            answer="Christopher Nolan directed Inception.",
            provenance=Provenance(chunk_ids=["c1"], entity_ids=[]),
            pipeline=pipeline,
            latency_ms=100.0,
            tokens_used=200,
            context_chunks=["Nolan directed it."],
        ),
        judge_score=JudgeScore(faithfulness=0.8, relevance=0.8),
        entity_hit_rate=1.0,
    )
    repo.save(result)
    return result


class TestListRuns:
    """GET /eval/runs"""

    def test_returns_200(self, client):
        response = client.get("/eval/runs")
        assert response.status_code == 200

    def test_returns_list(self, client):
        data = client.get("/eval/runs").json()
        assert isinstance(data, list)

    def test_new_run_appears(self, client):
        run_id = f"list-test-{uuid.uuid4().hex[:8]}"
        _seed_result(client, run_id=run_id)
        data = client.get("/eval/runs").json()
        run_ids = [r["run_id"] for r in data]
        assert run_id in run_ids

    def test_summary_has_required_fields(self, client):
        run_id = f"fields-test-{uuid.uuid4().hex[:8]}"
        _seed_result(client, run_id=run_id)
        data = client.get("/eval/runs").json()
        run = next(r for r in data if r["run_id"] == run_id)
        assert "timestamp" in run
        assert "total_results" in run
        assert "pipelines" in run

    def test_total_results_correct(self, client):
        run_id = f"total-test-{uuid.uuid4().hex[:8]}"
        _seed_result(client, run_id=run_id)
        data = client.get("/eval/runs").json()
        run = next(r for r in data if r["run_id"] == run_id)
        assert run["total_results"] == 1


class TestGetRun:
    """GET /eval/runs/{run_id}"""

    def test_returns_200_for_existing_run(self, client):
        run_id = f"get-test-{uuid.uuid4().hex[:8]}"
        _seed_result(client, run_id=run_id)
        response = client.get(f"/eval/runs/{run_id}")
        assert response.status_code == 200

    def test_returns_404_for_unknown_run(self, client):
        response = client.get("/eval/runs/nonexistent-run-id")
        assert response.status_code == 404

    def test_response_has_run_id(self, client):
        run_id = f"runid-test-{uuid.uuid4().hex[:8]}"
        _seed_result(client, run_id=run_id)
        data = client.get(f"/eval/runs/{run_id}").json()
        assert data["run_id"] == run_id

    def test_results_list_not_empty(self, client):
        run_id = f"nonempty-{uuid.uuid4().hex[:8]}"
        _seed_result(client, run_id=run_id)
        data = client.get(f"/eval/runs/{run_id}").json()
        assert len(data["results"]) == 1

    def test_result_has_answer(self, client):
        run_id = f"answer-{uuid.uuid4().hex[:8]}"
        _seed_result(client, run_id=run_id)
        data = client.get(f"/eval/runs/{run_id}").json()
        result = data["results"][0]
        assert "answer" in result
        assert result["answer"] != ""

    def test_result_has_faithfulness(self, client):
        run_id = f"faith-{uuid.uuid4().hex[:8]}"
        _seed_result(client, run_id=run_id)
        data = client.get(f"/eval/runs/{run_id}").json()
        result = data["results"][0]
        assert "faithfulness" in result
        assert 0.0 <= result["faithfulness"] <= 1.0

    def test_result_has_pipeline(self, client):
        run_id = f"pipe-{uuid.uuid4().hex[:8]}"
        _seed_result(client, run_id=run_id, pipeline="graphrag_local")
        data = client.get(f"/eval/runs/{run_id}").json()
        result = data["results"][0]
        assert result["pipeline"] == "graphrag_local"


class TestTriggerRun:
    """POST /eval/runs"""

    def test_returns_202(self, client):
        response = client.post("/eval/runs", json={"limit": 1})
        assert response.status_code == 202

    def test_response_has_run_id(self, client):
        data = client.post("/eval/runs", json={"limit": 1}).json()
        assert "run_id" in data
        assert data["run_id"] != ""

    def test_custom_run_id_preserved(self, client):
        custom_id = f"custom-{uuid.uuid4().hex[:8]}"
        data = client.post("/eval/runs", json={"run_id": custom_id, "limit": 1}).json()
        assert data["run_id"] == custom_id

    def test_invalid_pipeline_returns_422(self, client):
        response = client.post(
            "/eval/runs",
            json={"pipelines": ["nonexistent_pipeline"]},
        )
        assert response.status_code == 422

    def test_valid_pipeline_subset(self, client):
        response = client.post(
            "/eval/runs",
            json={"pipelines": ["traditional_rag"], "limit": 1},
        )
        assert response.status_code == 202


class TestScorecard:
    """GET /eval/runs/{run_id}/scorecard"""

    def test_returns_404_for_unknown_run(self, client):
        response = client.get("/eval/runs/unknown-run/scorecard")
        assert response.status_code == 404

    def test_returns_422_for_single_result(self, client):
        """Scorecard needs at least 2 results."""
        run_id = f"single-{uuid.uuid4().hex[:8]}"
        _seed_result(client, run_id=run_id)
        response = client.get(f"/eval/runs/{run_id}/scorecard")
        assert response.status_code == 422

    def test_returns_200_with_enough_results(self, client):
        run_id = f"score-{uuid.uuid4().hex[:8]}"
        _seed_result(client, run_id=run_id, pipeline="traditional_rag")
        _seed_result(client, run_id=run_id, pipeline="graphrag_local")
        response = client.get(f"/eval/runs/{run_id}/scorecard")
        assert response.status_code == 200

    def test_scorecard_has_rendered(self, client):
        run_id = f"render-{uuid.uuid4().hex[:8]}"
        _seed_result(client, run_id=run_id, pipeline="traditional_rag")
        _seed_result(client, run_id=run_id, pipeline="graphrag_local")
        data = client.get(f"/eval/runs/{run_id}/scorecard").json()
        assert "rendered" in data
        assert "SCORECARD" in data["rendered"].upper()

    def test_scorecard_has_winner_per_category(self, client):
        run_id = f"winner-{uuid.uuid4().hex[:8]}"
        _seed_result(client, run_id=run_id, pipeline="traditional_rag")
        _seed_result(client, run_id=run_id, pipeline="graphrag_local")
        data = client.get(f"/eval/runs/{run_id}/scorecard").json()
        assert isinstance(data["winner_per_category"], dict)

    def test_scorecard_has_overall_faithfulness(self, client):
        run_id = f"faith-sc-{uuid.uuid4().hex[:8]}"
        _seed_result(client, run_id=run_id, pipeline="traditional_rag")
        _seed_result(client, run_id=run_id, pipeline="graphrag_local")
        data = client.get(f"/eval/runs/{run_id}/scorecard").json()
        assert "overall_faithfulness" in data
        assert isinstance(data["overall_faithfulness"], dict)
