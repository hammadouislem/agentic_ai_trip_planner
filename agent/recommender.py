"""Node 2 component: ranks the attractions near the destination with the trained two-tower model."""
import random
from functools import lru_cache

from agent.tools import catalog, city_coords, haversine_km
from config import GROUP_SIZE, RECO_PATH

NEARBY_KM = 80  # day trips allowed to places within this radius of the destination


def candidates(city):
    """Ids of places in the destination city or within NEARBY_KM of it."""
    centre = city_coords(city)
    if centre is None:
        return list(catalog())
    return [i for i, p in catalog().items()
            if p["city"] == city or haversine_km(*centre, p["lat"], p["lon"]) <= NEARBY_KM]


@lru_cache(maxsize=1)
def _model_and_features():
    """Load the two-tower model and the catalog features once (None if unavailable)."""
    if not RECO_PATH.exists():
        return None
    try:
        import torch
        from training import two_tower
        from training.features import catalog_features
    except ImportError:
        return None
    ids = list(catalog())
    return two_tower.load(RECO_PATH), torch.tensor(catalog_features([catalog()[i] for i in ids])), ids


def heuristic_scores(prefs, ids):
    """Fallback scores: interest match + same city bonus, used when the model is not trained yet."""
    return {i: (catalog()[i]["category"] in prefs["interests"]) + 0.5 * (catalog()[i]["city"] == prefs["destination"])
            for i in ids}


def model_scores(prefs, ids):
    """Two-tower scores for the candidate ids (profile built from interests + budget)."""
    import torch
    from training.features import prototype_profile
    model, feats, all_ids = _model_and_features()
    profile = prototype_profile(feats.numpy(), [catalog()[i]["category"] for i in all_ids], prefs["interests"],
                                prefs["budget_dzd"], prefs["days"], GROUP_SIZE.get(prefs["group"], 1))
    scores = model.score_all(torch.tensor(profile).unsqueeze(0), feats)[0]
    pos = {i: j for j, i in enumerate(all_ids)}
    return {i: float(scores[pos[i]]) for i in ids}


def rank(prefs, k=12):
    """Return [(id, score)] best first, plus the method used ('two_tower' or 'heuristic')."""
    ids = candidates(prefs["destination"])
    method = "two_tower" if _model_and_features() else "heuristic"
    scores = model_scores(prefs, ids) if method == "two_tower" else heuristic_scores(prefs, ids)
    # small boost for the destination itself so day trips do not crowd out the city
    ranked = sorted(ids, key=lambda i: -(scores[i] + 0.3 * (catalog()[i]["city"] == prefs["destination"])))
    return [(i, round(scores[i], 3)) for i in ranked[:k]], method


def unranked(prefs, k=12, seed=0):
    """Ablation: candidates in random order (no recommender)."""
    ids = candidates(prefs["destination"])
    random.Random(seed).shuffle(ids)
    return [(i, 0.0) for i in ids[:k]], "none"
