"""Event parsing / local re-planning, and the LLM-select planner with an injected generator."""
from agent import planner
from agent.recommender import rank
from agent.replan import parse_event, replan
from agent.scheduler import greedy_plan
from agent.tools import catalog
from agent.validator import validate


def _plan(prefs):
    """Deterministic baseline plan for a preference dict."""
    return greedy_plan(prefs, [i for i, _ in rank(prefs, k=40)[0]])


def test_closed_site_prefers_whole_id_over_prefix():
    plan = {"days": [{"day": 1, "stops": [{"id": "timgad_museum", "start": "09:00"}]}]}
    assert parse_event("timgad_museum closed", plan)["site"] == "timgad_museum"
    assert parse_event("timgad closed today", plan)["site"] == "timgad"


def test_parse_event_types():
    plan = {"days": [{"day": 1, "stops": []}]}
    assert parse_event("heavy rain on day 2", plan)["type"] == "rain"
    assert parse_event("il y a de la pluie jour 1", plan)["day"] == 1
    ev = parse_event("budget cut to 20 000", plan)
    assert ev["type"] == "budget" and ev["budget"] == 20000


def test_rain_replan_is_local_and_indoor(prefs):
    plan = _plan(prefs)
    new, _, _ = replan(plan, "rain on day 2", prefs)
    assert new["days"][0] == plan["days"][0]
    assert all(catalog()[s["id"]]["indoor"] for s in new["days"][1]["stops"])


def test_closed_site_disappears(prefs):
    plan = _plan(prefs)
    site = plan["days"][0]["stops"][0]["id"]
    new, _, _ = replan(plan, f"{site} closed", prefs)
    assert all(s["id"] != site for d in new["days"] for s in d["stops"])


def test_parse_selection_drops_bad_numbers_and_repeats():
    ranked = [("a", 1.0), ("b", 0.9), ("c", 0.8)]
    assert planner.parse_selection("Day 1: 2, 9, 2\nDay 2: 1, 3\nDay 7: 3", ranked, 2) == [["b"], ["a", "c"]]


def test_select_plan_with_fake_llm_is_valid(prefs):
    ranked = rank(prefs, k=12)[0]
    plan, _, log = planner.select_plan(prefs, ranked, {}, "2026-05-01", generate=lambda _: "Day 1: 1, 2\nDay 2: 3, 4")
    assert plan is not None and validate(plan, prefs) == []
    assert [c["tool"] for c in log] == ["get_weather", "get_weather"]
    chosen = {s["id"] for d in plan["days"] for s in d["stops"]}
    assert chosen <= {ranked[k][0] for k in range(4)}  # the scheduler may drop choices, never add its own


def test_select_plan_returns_none_on_garbage(prefs):
    plan, _, _ = planner.select_plan(prefs, rank(prefs)[0], {}, "2026-05-01", generate=lambda _: "I cannot help")
    assert plan is None
