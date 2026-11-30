"""City recognition over all catalogue wilayas: languages, accents, Arabic prefixes, no false positives."""
import pytest

from agent.extractor import find_city
from agent.lexicon import CITY_ALIASES
from agent.tools import catalog


@pytest.mark.parametrize("text,city", [
    ("3 jours à Béjaïa en famille", "Bejaia"), ("habit nrouh l bgayet", "Bejaia"), ("2 days in Annaba", "Annaba"),
    ("أريد زيارة عنابة يومين", "Annaba"), ("بغيت نروح لوهران", "Oran"), ("3 days in El Oued", "El Oued"),
    ("Tizi Ouzou weekend", "Tizi Ouzou"), ("sidi bel abbes 2 jours", "Sidi Bel Abbes"),
    ("Je veux visiter l'Algérie, 3 jours à Oran", "Oran"),  # 'alger' inside 'algérie' must not win
])
def test_find_city(text, city):
    assert find_city(text) == city


@pytest.mark.parametrize("text", ["trip to Paris 3 days", "I eat an orange", "a similar family trip"])
def test_no_false_city(text):
    assert find_city(text) is None


def test_every_catalogue_city_has_aliases_and_is_found_by_name():
    cities = {p["city"] for p in catalog().values()}
    assert cities <= set(CITY_ALIASES)
    assert all(find_city(f"3 days in {c}") == c for c in cities)
