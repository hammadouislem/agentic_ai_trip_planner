"""Trains the two-tower recommender on real Algerian likes (DuksMaps) instead of Yelp, and compares losses.

Why: the Yelp-trained model scores below random on Algerian users (domain shift + English-only text features).

Data:   201 DuksMaps users with >= 3 liked places (rating 4-5), 366 places. The TEST split is exactly the one of
        evaluation/eval_reco_algeria.py (one held-out like per user, same seed), so numbers are comparable.
        From each user's remaining likes one more is held out for VALIDATION (users with >= 3 remaining likes).
Model:  training/two_tower.TwoTower on the shared 390-d item features (category, price level, sentence embedding).
Losses: "bce"     - pointwise BCE with uniform random negatives (what train_recommender.py uses);
        "softmax" - full softmax over all 366 items with a learnable temperature. The catalog is small, so the
                    sampled-softmax approximation and its popularity (logQ) correction (Yi et al., RecSys 2019) are
                    unnecessary: we use the exact softmax and mask the user's other known likes (false negatives).
Report: mean +- std over seeds on test, paired bootstrap vs popularity (per-user NDCG@10), saved to
        evaluation/results/reco_duksmaps_metrics.json. --save writes the best model to config.RECO_PATH.

Run:    python -m training.train_reco_duksmaps                    # English MiniLM (default EMBED_MODEL)
        EMBED_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 python -m training.train_reco_duksmaps
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from config import DUKSMAPS, EMBED_MODEL, RECO_PATH, RESULTS
from data.build_catalog import CATEGORY_OF_KIND, detect_kind, dm_latin
from evaluation.eval_reco_algeria import user_splits
from evaluation.metrics import paired_bootstrap, per_user_recall_ndcg, recall_ndcg_at_k
from training import two_tower
from training.features import build_item_matrix
from training.reco_data import make_profile

GRID = {"loss": ["bce", "softmax"], "lr": [1e-3, 3e-4], "dim": [32, 64], "weight_decay": [0.0, 1e-4]}
MAX_EPOCHS, PATIENCE = 60, 8


def item_features(places: list[dict]) -> np.ndarray:
    """390-d features per place: category, unknown price level, embedding of name + kind + wilaya + description."""
    cats, texts = [], []
    for p in places:
        kind = detect_kind(dm_latin(p), slug=p["category_slug"])
        cat = "nature" if p["category_slug"] != "mnatk-syahy" else CATEGORY_OF_KIND.get(kind, "culture")
        wilaya = str(p.get("wilaya", ""))
        cats.append(cat)
        texts.append(f"{dm_latin(p)}. {cat}. {kind.replace('_', ' ')}. {wilaya}. {(p.get('description') or '')[:300]}")
    return build_item_matrix(cats, [0.25] * len(places), texts)  # no DuksMaps prices -> Yelp's default level


def split_with_validation(places: list[dict], seed: int) -> list[dict]:
    """Test = eval_reco_algeria's held-out like; validation = one more held-out like when >= 3 remain."""
    rng, users = np.random.default_rng(seed + 1), []
    for train, test, seen in user_splits(places, seed):
        train = list(train)
        val = train.pop(rng.integers(len(train))) if len(train) >= 3 else None
        users.append({"train": np.array(train), "val": val, "test": test, "seen": set(seen)})
    return users


def training_examples(users: list[dict], feats: np.ndarray):
    """Leave-one-out (profile without item j, item j) positives, plus each user's other known items to mask."""
    U, pos, masks = [], [], []
    for u in users:
        for j, item in enumerate(u["train"]):
            if len(u["train"]) < 2:
                continue
            U.append(make_profile(feats, np.delete(u["train"], j)))
            pos.append(item)
            masks.append(sorted((u["seen"] - {u["val"], u["test"]}) - {item}))
    return np.stack(U).astype(np.float32), np.asarray(pos), masks


def loss_fn(model, items: torch.Tensor, U, pos, masks, loss: str, rng: np.random.Generator, n_neg: int = 4):
    """Batch loss: exact softmax over all items (with false-negative masking) or BCE with random negatives."""
    if loss == "softmax":
        logits = model.logits(U.unsqueeze(1), items.unsqueeze(0))  # [B, n_items]
        for r, m in enumerate(masks):
            if m:
                logits[r, m] = float("-inf")
        return F.cross_entropy(logits, pos)
    negs = torch.as_tensor(rng.integers(0, len(items), (len(pos), n_neg)))
    cand = torch.cat([pos.unsqueeze(1), negs], 1)  # [B, 1 + n_neg]
    y = torch.zeros_like(cand, dtype=torch.float32)
    y[:, 0] = 1.0
    logits = model.logits(U.unsqueeze(1), items[cand])
    return F.binary_cross_entropy_with_logits(logits, y)


def evaluate(model, users, feats, part: str, k: int = 10, per_user: bool = False):
    """Recall/NDCG@k on 'val' or 'test'; profile = all train likes (+ val likes when testing); seen items masked."""
    rows = [u for u in users if u[part] is not None]
    hist = lambda u: np.append(u["train"], u["val"]) if part == "test" and u["val"] is not None else u["train"]
    profiles = np.stack([make_profile(feats, hist(u)) for u in rows]).astype(np.float32)
    scores = model.score_all(torch.tensor(profiles), torch.tensor(feats)).numpy() if model is not None else None
    targets = [{u[part]} for u in rows]
    excluded = [u["seen"] - {u[part]} for u in rows]
    if per_user:
        return per_user_recall_ndcg(scores, targets, excluded, k)
    return recall_ndcg_at_k(scores, targets, excluded, k)


def train(users, feats, loss, lr, dim, weight_decay, seed, batch=64):
    """Adam with early stopping on validation NDCG@10; returns (best model, best val metrics, epochs)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    U, pos, masks = training_examples(users, feats)
    items = torch.tensor(feats)
    model = two_tower.TwoTower(feats.shape[1], dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, bad, epoch = None, None, 0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = rng.permutation(len(pos))
        for s in range(0, len(order), batch):
            b = order[s:s + batch]
            opt.zero_grad()
            loss_fn(model, items, torch.tensor(U[b]), torch.tensor(pos[b]), [masks[i] for i in b], loss, rng).backward()
            opt.step()
        val = evaluate(model, users, feats, "val")
        if best is None or val["ndcg@10"] > best["ndcg@10"]:
            best, best_state, bad = val, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model.eval(), best, epoch


def baselines(users, feats, n_items):
    """Per-user test NDCG/recall for popularity (train+val likes only), random and untrained content cosine."""
    rows = [u for u in users if u["test"] is not None]
    pop = Counter(i for u in users for i in list(u["train"]) + ([u["val"]] if u["val"] is not None else []))
    targets, excluded = [{u["test"]} for u in rows], [u["seen"] - {u["test"]} for u in rows]
    hist = lambda u: np.append(u["train"], u["val"]) if u["val"] is not None else u["train"]
    profiles = np.stack([make_profile(feats, hist(u)) for u in rows])
    scores = {"popularity": np.tile([pop[i] for i in range(n_items)], (len(rows), 1)).astype(float),
              "random": np.random.default_rng(0).random((len(rows), n_items)),
              "content_cosine": profiles @ feats.T}
    return {n: per_user_recall_ndcg(s, targets, excluded) for n, s in scores.items()}


def main():
    """Grid search on validation (seed 0), retrain the best config of each loss on N seeds, report on test."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--split_seed", type=int, default=0, help="must match eval_reco_algeria --seed")
    ap.add_argument("--save", action="store_true", help=f"write the best model to {RECO_PATH}")
    args = ap.parse_args()

    places = json.loads(DUKSMAPS.read_text(encoding="utf-8"))
    feats = item_features(places)
    users = split_with_validation(places, args.split_seed)
    print(f"{len(users)} users, {len(places)} items, {sum(u['val'] is not None for u in users)} with a val like, "
          f"embedder {EMBED_MODEL}")

    sweep = []
    for cfg in [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]:
        _, val, ep = train(users, feats, seed=0, **cfg)
        sweep.append({**cfg, **val, "epochs": ep})
        print(f"  {cfg} -> val ndcg@10={val['ndcg@10']:.3f} ({ep} ep)")

    base = baselines(users, feats, len(places))
    report = {"embed_model": EMBED_MODEL, "users": len(users), "items": len(places), "sweep": sweep,
              "baselines_test": {n: {"recall@10": float(r.mean()), "ndcg@10": float(nd.mean())}
                                 for n, (r, nd) in base.items()}, "two_tower_test": {}}
    best_overall = None
    for loss in GRID["loss"]:
        cfg = max((s for s in sweep if s["loss"] == loss), key=lambda s: s["ndcg@10"])
        cfg = {k: cfg[k] for k in GRID}
        runs, per_user = [], []
        for seed in range(args.seeds):
            model, val, _ = train(users, feats, seed=seed, **cfg)
            rec, nd = evaluate(model, users, feats, "test", per_user=True)
            runs.append({"seed": seed, "val_ndcg@10": val["ndcg@10"], "recall@10": float(rec.mean()),
                         "ndcg@10": float(nd.mean())})
            per_user.append(nd)
            if best_overall is None or val["ndcg@10"] > best_overall[0]:
                best_overall = (val["ndcg@10"], model, cfg)
        mean_nd = np.mean(per_user, axis=0)  # per-user NDCG averaged over seeds
        report["two_tower_test"][loss] = {
            "config": cfg, "runs": runs,
            "ndcg@10_mean": float(np.mean([r["ndcg@10"] for r in runs])),
            "ndcg@10_std": float(np.std([r["ndcg@10"] for r in runs])),
            "recall@10_mean": float(np.mean([r["recall@10"] for r in runs])),
            "recall@10_std": float(np.std([r["recall@10"] for r in runs])),
            "vs_popularity_ndcg@10": paired_bootstrap(mean_nd, base["popularity"][1]),
            "vs_content_cosine_ndcg@10": paired_bootstrap(mean_nd, base["content_cosine"][1])}

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "reco_duksmaps_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nTest (one held-out like per user, k=10):")
    for n, m in report["baselines_test"].items():
        print(f"  {n:22} recall={m['recall@10']:.3f}  ndcg={m['ndcg@10']:.3f}")
    for loss, m in report["two_tower_test"].items():
        vp = m["vs_popularity_ndcg@10"]
        print(f"  two_tower[{loss:7}]     recall={m['recall@10_mean']:.3f}+-{m['recall@10_std']:.3f}  "
              f"ndcg={m['ndcg@10_mean']:.3f}+-{m['ndcg@10_std']:.3f}  vs popularity {vp['diff']:+.3f} "
              f"[{vp['lo']:+.3f}, {vp['hi']:+.3f}] p={vp['p']:.3f}")
    if args.save:
        _, model, cfg = best_overall
        two_tower.save(model, RECO_PATH, cfg["dim"], trained_on="duksmaps", **cfg)
        print(f"Saved best model ({cfg}) to {RECO_PATH}")


if __name__ == "__main__":
    main()
