"""Tests the two-tower (Yelp- or DuksMaps-trained) on real Algerian users (DuksMaps reviews) vs baselines.

Items = all 366 DuksMaps places, featurised by training/train_reco_duksmaps.item_features.
Users = reviewers who liked (rated 4-5) at least MIN_LIKES distinct places. For each user one liked place is
held out; the profile is built from the others (same make_profile as training) and every system ranks all
places the user did not review. Reported: Recall@10 / NDCG@10 against popularity and random baselines.
"""
import argparse
import json
from collections import Counter, defaultdict

import numpy as np

from config import DUKSMAPS, RECO_PATH, RESULTS
from evaluation.metrics import recall_ndcg_at_k

MIN_LIKES = 3


def user_splits(places, seed):
    """Leave-one-out split: (train item indices, held-out index, all reviewed indices) per qualifying user."""
    liked, seen = defaultdict(set), defaultdict(set)
    for j, p in enumerate(places):
        for r in p["reviews"]:
            uid = (r.get("user") or {}).get("id")
            if uid is None:
                continue
            seen[uid].add(j)
            if r.get("rate") in (4, 5):
                liked[uid].add(j)
    rng, users = np.random.default_rng(seed), []
    for uid, items in sorted(liked.items()):
        if len(items) >= MIN_LIKES:
            items = sorted(items)
            test = items[rng.integers(len(items))]
            users.append(([i for i in items if i != test], test, seen[uid]))
    return users


def main():
    """Score every system on the held-out likes and save evaluation/results/reco_algeria_metrics.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    places = json.loads(DUKSMAPS.read_text(encoding="utf-8"))
    users = user_splits(places, args.seed)
    targets = [{t} for _, t, _ in users]
    excluded = [s - {t} for _, t, s in users]
    pop = Counter(i for tr, _, _ in users for i in tr)  # likes seen in the profiles only (no test leakage)
    systems = {"popularity": np.tile([pop[i] for i in range(len(places))], (len(users), 1)).astype(float),
               "random": np.random.default_rng(args.seed).random((len(users), len(places)))}
    try:
        import torch
        from training.reco_data import make_profile
        from training.train_reco_duksmaps import item_features  # same features the DuksMaps model is trained on
        feats = item_features(places)
        profiles = np.stack([make_profile(feats, np.array(tr)) for tr, _, _ in users]).astype(np.float32)
        systems["content_cosine (no training)"] = profiles @ feats.T
        if RECO_PATH.exists():
            from training import two_tower
            model = two_tower.load(RECO_PATH)
            label = f"two_tower ({getattr(model, 'meta', {}).get('trained_on', 'yelp')}-trained)"
            systems[label] = model.score_all(torch.tensor(profiles), torch.tensor(feats)).numpy()
        else:
            print(f"No trained model at {RECO_PATH}: run training/train_recommender.py first to score the two-tower.")
    except ImportError as e:
        print(f"Embedding-based systems skipped ({e}); install sentence-transformers and torch.")
    report = {"users": len(users), "items": len(places), "min_likes": MIN_LIKES, "k": args.k,
              "systems": {n: recall_ndcg_at_k(s, targets, excluded, args.k) for n, s in systems.items()}}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "reco_algeria_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{len(users)} DuksMaps users with >= {MIN_LIKES} liked places, {len(places)} places")
    for name, m in report["systems"].items():
        print(f"  {name:30} " + "  ".join(f"{k}={v:.3f}" for k, v in m.items()))


if __name__ == "__main__":
    main()
