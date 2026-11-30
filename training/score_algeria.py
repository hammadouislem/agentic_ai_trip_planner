"""Scores the Algerian catalog through the trained towers for sample profiles (sanity check of rankings)."""
import json

import torch

from config import ATTRACTIONS, RECO_PATH, RESULTS
from training import two_tower
from training.features import catalog_features, prototype_profile

SAMPLE_PROFILES = [
    {"name": "history lover, mid budget", "interests": ["history"], "budget_dzd": 40000, "days": 3},
    {"name": "foodie couple", "interests": ["food", "culture"], "budget_dzd": 60000, "days": 3},
    {"name": "nature, high budget", "interests": ["nature"], "budget_dzd": 150000, "days": 4},
    {"name": "architecture, low budget", "interests": ["architecture"], "budget_dzd": 10000, "days": 3},
]


def rank_catalog(model, places, feats, prefs, k=10):
    """Return the top-k (name, city, category, score) for one preference profile."""
    profile = prototype_profile(feats, [p["category"] for p in places], prefs["interests"], prefs["budget_dzd"],
                                prefs["days"])
    scores = model.score_all(torch.tensor(profile).unsqueeze(0), torch.tensor(feats))[0]
    order = scores.argsort(descending=True)[:k]
    return [(places[i]["name"], places[i]["city"], places[i]["category"], round(float(scores[i]), 3)) for i in order]


def category_precision(ranking, interests):
    """Share of the top-k whose category matches one of the interests."""
    return sum(r[2] in interests for r in ranking) / len(ranking)


def main():
    """Print the top-10 per sample profile and save them to evaluation/results."""
    with open(ATTRACTIONS, encoding="utf-8") as f:
        places = json.load(f)
    model, feats = two_tower.load(RECO_PATH), catalog_features(places)
    report = {}
    for prefs in SAMPLE_PROFILES:
        ranking = rank_catalog(model, places, feats, prefs)
        prec = category_precision(ranking, prefs["interests"])
        report[prefs["name"]] = {"top10": ranking, "category_precision@10": prec}
        print(f"\n== {prefs['name']} (interest match {prec:.0%})")
        for name, city, cat, s in ranking:
            print(f"  {s:6.3f}  {name} ({city}, {cat})")
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "algeria_rankings.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
