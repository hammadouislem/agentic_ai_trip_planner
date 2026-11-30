"""Extractor: type coercion, city mapping and the keyword baseline."""
import pytest

from agent.extractor import canonical_city, clean, rule_extract, to_int


@pytest.mark.parametrize("value,expected", [
    (3, 3), ("3", 3), ("3 days", 3), (2.0, 2), ("30 000", 30000), ("30,000", 30000), ("30.000 DA", 30000),
    ("30k", 30000), ("1.5k", 1500), ("about 4", 4), ("3 km", 3)])
def test_to_int(value, expected):
    assert to_int(value, -1) == expected


def test_to_int_default_when_no_number():
    assert to_int("a few", 7) == 7
    assert to_int(True, 7) == 7


@pytest.mark.parametrize("value,expected", [
    ("Alger", "Algiers"), ("ALGIERS ", "Algiers"), ("وهران", "Oran"), ("wahran", "Oran"), ("Sétif", "Setif"),
    ("Paris", None), ("", None), (None, None)])
def test_canonical_city(value, expected):
    assert canonical_city(value) == expected


def test_clean_never_crashes_on_llm_strings():
    out = clean({"destination": "constantine", "days": "3 days", "budget_dzd": "25 000 DA",
                 "interests": "History", "group": "Family"})
    assert out == {"destination": "Constantine", "days": 3, "budget_dzd": 25000, "interests": ["history"],
                   "group": "family"}


def test_clean_unknown_city_falls_back_and_days_are_clamped():
    out = clean({"destination": "Paris", "days": 40})
    assert out["destination"] == "Algiers" and out["days"] == 10


def test_make_is_not_food():
    assert "food" not in rule_extract("Can you make me a 2 day plan for Batna? history, alone")["interests"]


def test_rule_extract_template_request():
    got = rule_extract("I want to visit Batna for 2 days with 30000 DZD, traveling alone, I love history.")
    assert got == {"destination": "Batna", "days": 2, "budget_dzd": 30000, "interests": ["history"], "group": "solo"}
