"""Validator rules and the deterministic scheduler (whose plans must pass the validator)."""
import pytest

from agent import scheduler
from agent.recommender import rank
from agent.tools import catalog
from agent.validator import validate


def test_valid_plan_has_no_errors(prefs):
    plan = {"days": [{"day": 1, "stops": [{"id": "timgad", "start": "09:00"}]}, {"day": 2, "stops": []}]}
    assert validate(plan, prefs) == []


def test_unknown_id_duplicate_and_day_count(prefs):
    plan = {"days": [{"day": 1, "stops": [{"id": "atlantis", "start": "09:00"}, {"id": "timgad", "start": "10:00"}]},
                     {"day": 2, "stops": [{"id": "timgad", "start": "09:00"}]},
                     {"day": 3, "stops": []}]}
    errors = " | ".join(validate(plan, prefs))
    assert "unknown attraction id 'atlantis'" in errors
    assert "already visited" in errors
    assert "Plan has 3 days" in errors


def test_opening_hours_and_overlap(prefs):
    # Timgad is open 09:00-17:00 (OSM) and takes 2.5 h: starting 16:00 overruns; the museum cannot start at 16:30
    plan = {"days": [{"day": 1, "stops": [{"id": "timgad", "start": "16:00"},
                                          {"id": "timgad_museum", "start": "16:30"}]},
                     {"day": 2, "stops": []}]}
    errors = " | ".join(validate(plan, prefs))
    assert "but open 09:00 - 17:00" in errors
    assert "you can only arrive" in errors


def test_schedule_day_times_are_increasing():
    stops = scheduler.schedule_day(["timgad", "timgad_museum"])
    starts = [s["start"] for s in stops]
    assert starts == sorted(starts) and starts[0] >= "09:00"


@pytest.mark.parametrize("dest,interests,group,days,budget", [
    ("Batna", ["history"], "solo", 2, 30000), ("Algiers", ["culture", "food"], "family", 3, 20000),
    ("Constantine", ["architecture"], "couple", 4, 10000), ("Djanet", ["nature"], "friends", 2, 50000)])
def test_greedy_plan_always_passes_validator(dest, interests, group, days, budget):
    p = {"destination": dest, "days": days, "budget_dzd": budget, "interests": interests, "group": group}
    plan = scheduler.greedy_plan(p, [i for i, _ in rank(p, k=40)[0]])
    assert validate(plan, p) == []


def test_rainy_day_gets_only_indoor_stops(prefs):
    plan = scheduler.greedy_plan(prefs, [i for i, _ in rank(prefs, k=40)[0]], rainy_days={1})
    assert all(catalog()[s["id"]]["indoor"] for s in plan["days"][0]["stops"])
