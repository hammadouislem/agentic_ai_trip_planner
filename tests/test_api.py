"""HTTP API tests: request validation, response shape, re-planning. The agent itself is faked (fast, offline)."""
import pytest
from fastapi.testclient import TestClient

from agent.tools import catalog
from app import api


@pytest.fixture
def client(monkeypatch, prefs):
    """API client whose agent returns a fixed two-day plan built from real catalogue ids."""
    ids = [i for i, p in catalog().items() if p["city"] == prefs["destination"]][:3]
    plan = {"days": [{"day": 1, "date": "2026-12-01", "stops": [{"id": ids[0], "start": "09:00", "note": "n"},
                                                                {"id": "not_a_place", "start": "11:00"}]},
                     {"day": 2, "date": "2026-12-02", "stops": [{"id": i, "start": "09:00"} for i in ids[1:]]}]}

    def fake_agent(query, start, **flags):
        assert flags == {"use_recommender": True, "use_rag": False, "use_validator": True}
        return {"prefs": prefs, "plan": plan, "cost_dzd": 0, "latency_s": 0.1, "loops": 0,
                "extract_source": "rule", "rank_method": "model", "plan_mode": "scripted",
                "ranked": [(i, 0.5) for i in ids], "facts": {ids[0]: ["a fact"]}, "trace": ["t"], "tool_log": []}

    monkeypatch.setattr(api, "run_agent", fake_agent)
    return TestClient(api.app)


def test_plan_shape_and_unknown_ids_dropped(client):
    r = client.post("/api/plan", json={"query": "3 days in Algiers", "use_rag": False})
    assert r.status_code == 200
    body = r.json()
    assert set(body) >= {"prefs", "plan", "days", "errors", "metrics", "ranked", "facts", "trace", "unverified"}
    assert [len(d["stops"]) for d in body["days"]] == [1, 2]  # 'not_a_place' is not shown
    stop = body["days"][0]["stops"][0]
    assert stop["name"] and isinstance(stop["lat"], float) and stop["start"] == "09:00"
    assert all(isinstance(r["score"], float) for r in body["ranked"])


def test_plan_rejects_empty_query(client):
    assert client.post("/api/plan", json={"query": ""}).status_code == 422


def test_replan_rain_changes_only_one_day(client):
    body = client.post("/api/plan", json={"query": "3 days in Algiers", "use_rag": False}).json()
    r = client.post("/api/replan", json={"plan": body["plan"], "prefs": body["prefs"], "event": "rain on day 2"})
    assert r.status_code == 200
    new = r.json()
    assert new["event"]["type"] == "rain" and isinstance(new["changes"], list)
    assert new["plan"]["days"][0] == body["plan"]["days"][0]  # day 1 untouched


def test_health(client):
    assert client.get("/api/health").json()["ok"] is True


def test_results_reads_colab_copy_first(tmp_path, monkeypatch):
    """The Evaluation page prefers the imported GPU results and parses the summary CSV into numbers."""
    import json
    colab, local = tmp_path / "results_colab", tmp_path / "results"
    for d, backend in ((colab, "hf"), (local, "rule")):
        d.mkdir()
        (d / "system_stats.json").write_text(json.dumps({"meta": {"llm_backend": backend}, "ci": {}, "vs_full_system": {}}))
    (colab / "system_summary.csv").write_text("system,constraint_satisfied,tool_call_accuracy\nfull_system,1.0,1.0\nplain_llm,0.0,\n")
    (colab / "extractor_hard_metrics.json").write_text(json.dumps({"lora": {"overall": {"macro_f1": 0.83}}, "examples": []}))
    monkeypatch.setattr(api, "RESULT_DIRS", [colab, local])
    body = TestClient(api.app).get("/api/results").json()
    assert body["available"] and body["source"] == "colab_gpu" and body["meta"]["llm_backend"] == "hf"
    assert body["system"]["summary"][1] == {"system": "plain_llm", "constraint_satisfied": 0.0, "tool_call_accuracy": None}
    assert body["extractor"]["hard"]["lora"]["overall"]["macro_f1"] == 0.83 and body["extractor"]["split"] is None


def test_results_unavailable_without_files(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "RESULT_DIRS", [tmp_path / "missing"])
    assert TestClient(api.app).get("/api/results").json() == {"available": False}
