"""Loads interactions, builds item features, per-user splits, user profiles and training pairs."""
import numpy as np
import pandas as pd

from config import INTERACTIONS, ITEMS, TRAINING
from training.features import EMB_DIM, build_item_matrix

LIKE_THRESHOLD = 4.0
FEATURE_CACHE = TRAINING / "item_features.npy"


def load_items():
    """Return the items table and its feature matrix (cached on disk because embedding is slow)."""
    items = pd.read_csv(ITEMS).reset_index(drop=True)
    if FEATURE_CACHE.exists() and np.load(FEATURE_CACHE).shape[0] == len(items):
        return items, np.load(FEATURE_CACHE)
    feats = build_item_matrix(items.category, items.price_level, items.text.fillna(""))
    np.save(FEATURE_CACHE, feats)
    return items, feats


def split_users(seed=42):
    """Per user: hold out 20% of liked items for test and 10% for validation, rest is train."""
    df = pd.read_csv(INTERACTIONS)
    rng = np.random.default_rng(seed)
    item_index = {it: i for i, it in enumerate(pd.read_csv(ITEMS).item)}
    df = df[df.item.isin(item_index)].copy()
    df["idx"] = df.item.map(item_index)
    users = []
    for _, g in df.groupby("user"):
        liked = g[g.rating >= LIKE_THRESHOLD].idx.to_numpy().copy()  # pandas 3 returns read-only views
        if len(liked) < 4:
            continue
        rng.shuffle(liked)
        n_test, n_val = max(1, int(0.2 * len(liked))), max(1, int(0.1 * len(liked)))
        users.append({"train": liked[n_test + n_val:], "val": liked[n_test:n_test + n_val],
                      "test": liked[:n_test], "seen": set(g.idx)})
    return users


def make_profile(feats, idx):
    """User profile = mean features of liked items, embedding part re-normalised to unit length."""
    p = feats[idx].mean(0)
    emb = p[-EMB_DIM:]
    p[-EMB_DIM:] = emb / (np.linalg.norm(emb) + 1e-8)
    return p


def training_pairs(users, feats, n_neg=4, seed=0):
    """Positives = (profile without the item, liked item); negatives = random unvisited items."""
    rng = np.random.default_rng(seed)
    n_items = len(feats)
    U, I, Y = [], [], []
    for u in users:
        tr = u["train"]
        for j, item in enumerate(tr):
            prof = make_profile(feats, np.delete(tr, j))  # leave-one-out avoids trivial self-matching
            U.append(prof); I.append(item); Y.append(1.0)
            negs = rng.integers(0, n_items, n_neg * 2)
            for neg in [n for n in negs if n not in u["seen"]][:n_neg]:
                U.append(prof); I.append(neg); Y.append(0.0)
    return np.stack(U).astype(np.float32), np.asarray(I), np.asarray(Y, dtype=np.float32)


def eval_profiles(users, feats, part):
    """Profiles from all train items for users evaluated on `part` ('val' or 'test')."""
    profiles = np.stack([make_profile(feats, u["train"]) for u in users]).astype(np.float32)
    targets = [set(u[part]) for u in users]
    excluded = [u["seen"] - set(u[part]) for u in users]
    return profiles, targets, excluded


def popularity_scores(users, n_items):
    """Like counts on the training portion (popularity baseline)."""
    counts = np.zeros(n_items, dtype=np.float32)
    for u in users:
        np.add.at(counts, u["train"], 1.0)
    return counts
