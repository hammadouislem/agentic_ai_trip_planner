"""Shared item feature format: category one-hot (5) + price level (1) + description embedding (384) = 390."""
from functools import lru_cache

import numpy as np

from config import CATEGORIES, EMBED_MODEL

EMB_DIM = 384
FEATURE_DIM = len(CATEGORIES) + 1 + EMB_DIM


@lru_cache(maxsize=1)
def get_embedder():
    """Load the sentence-transformers model once."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


def embed(texts, batch_size=256):
    """Return L2-normalised 384-d embeddings for a list of texts."""
    return get_embedder().encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 1000).astype(np.float32)


def category_vector(categories):
    """Multi-hot vector over CATEGORIES (averaged so it sums to 1 when non-empty)."""
    v = np.zeros(len(CATEGORIES), dtype=np.float32)
    for c in categories:
        if c in CATEGORIES:
            v[CATEGORIES.index(c)] = 1.0
    return v / v.sum() if v.sum() else v


def price_level_from_dzd(price_dzd):
    """Map an Algerian per-person price to the 0-1 level scale used by Yelp's $ to $$$$.

    Unknown price (None) -> 0.25, the same default prepare_interactions.py gives Yelp items without a price.
    """
    if price_dzd is None:
        return 0.25
    for limit, level in [(0, 0.0), (300, 0.25), (1000, 0.5), (3000, 0.75)]:
        if price_dzd <= limit:
            return level
    return 1.0


def budget_level(budget_dzd, days, group_size=1):
    """Map a trip budget to the same price-level scale (per person per day)."""
    per_day = budget_dzd / max(days, 1) / max(group_size, 1)
    for limit, level in [(3000, 0.25), (8000, 0.5), (15000, 0.75)]:
        if per_day <= limit:
            return level
    return 1.0


def build_item_matrix(categories, price_levels, texts):
    """Stack features for many items: rows of [category | price | embedding]."""
    cats = np.stack([category_vector([c]) for c in categories])
    prices = np.asarray(price_levels, dtype=np.float32).reshape(-1, 1)
    return np.hstack([cats, prices, embed(texts)]).astype(np.float32)


def catalog_features(places):
    """Feature matrix for the Algerian attractions in the same format as the public items."""
    texts = [f"{p['name']}. {p['category']}. {p.get('kind', '').replace('_', ' ')}. {p['description']}" for p in places]
    return build_item_matrix([p["category"] for p in places],
                             [price_level_from_dzd(p["price_dzd"]) for p in places], texts)


def prototype_profile(item_feats, item_categories, interests, budget_dzd, days, group_size=1):
    """Inference-time profile in the SAME distribution the towers were trained on.

    Training profiles are the mean features of a user's liked items (reco_data.make_profile). A new user only
    states interests, so we use the mean of the catalog items in those categories as pseudo-likes, re-normalise
    the embedding part, and set the price slot from the budget. This removes the train/serve skew of
    profile_from_prefs, whose embedding is a sentence ("I love history") the user tower never saw in training.
    """
    idx = [j for j, c in enumerate(item_categories) if c in (interests or [])] or list(range(len(item_categories)))
    p = np.asarray(item_feats, dtype=np.float32)[idx].mean(0)
    emb = p[-EMB_DIM:]
    p[-EMB_DIM:] = emb / (np.linalg.norm(emb) + 1e-8)
    p[:len(CATEGORIES)] = category_vector(interests or [])  # the stated interests, not the catalog mix
    p[len(CATEGORIES)] = budget_level(budget_dzd, days, group_size)
    return p.astype(np.float32)


def profile_from_prefs(interests, budget_dzd, days, group_size=1):
    """Older inference profile from a sentence embedding (kept for comparison; see prototype_profile)."""
    text = "I love " + ", ".join(interests or ["sightseeing"])
    return np.concatenate([category_vector(interests), [budget_level(budget_dzd, days, group_size)],
                           embed([text])[0]]).astype(np.float32)
