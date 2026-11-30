"""Trains the two-tower recommender (optional hyper-parameter sweep) and compares it to popularity."""
import argparse
import itertools
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import RECO_PATH, RESULTS
from evaluation.metrics import recall_ndcg_at_k
from training import reco_data, two_tower

GRID = {"lr": [1e-3, 1e-4], "epochs": [10, 20], "batch": [128, 256], "dim": [32, 64]}


def train_one(U, I, Y, feats, lr, epochs, batch, dim, seed=0):
    """Train a TwoTower with Adam + BCE and return the model."""
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = two_tower.TwoTower(feats.shape[1], dim).to(device)
    item_feats = torch.tensor(feats, device=device)
    loader = DataLoader(TensorDataset(torch.tensor(U), torch.tensor(I), torch.tensor(Y)),
                        batch_size=batch, shuffle=True)
    opt, loss_fn = torch.optim.Adam(model.parameters(), lr=lr), nn.BCEWithLogitsLoss()
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for u, i, y in loader:
            opt.zero_grad()
            loss = loss_fn(model.logits(u.to(device), item_feats[i.to(device)]), y.to(device))
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        if epoch == epochs - 1 or epoch % 5 == 0:
            print(f"  epoch {epoch + 1}/{epochs} loss={total / len(Y):.4f}")
    return model.cpu()


def evaluate(model, users, feats, part, k=10):
    """Recall@k / NDCG@k of the model on the 'val' or 'test' held-out likes."""
    profiles, targets, excluded = reco_data.eval_profiles(users, feats, part)
    scores = model.score_all(torch.tensor(profiles), torch.tensor(feats)).numpy()
    return recall_ndcg_at_k(scores, targets, excluded, k)


def evaluate_popularity(users, feats, part, k=10):
    """Same metrics for the popularity baseline (identical ranking for every user)."""
    _, targets, excluded = reco_data.eval_profiles(users, feats, part)
    pop = reco_data.popularity_scores(users, len(feats))
    return recall_ndcg_at_k(np.tile(pop, (len(users), 1)), targets, excluded, k)


def main():
    """Run one config or the full sweep, keep the best on validation, report test vs popularity."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true", help="try the full grid (16 runs)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--dim", type=int, default=64)
    args = ap.parse_args()

    items, feats = reco_data.load_items()
    users = reco_data.split_users()
    U, I, Y = reco_data.training_pairs(users, feats)
    print(f"{len(items)} items, {len(users)} users, {len(Y)} training pairs ({int(Y.sum())} positives)")

    configs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())] if args.sweep else \
        [{"lr": args.lr, "epochs": args.epochs, "batch": args.batch, "dim": args.dim}]
    best, sweep_log = None, []
    for cfg in configs:
        print("Config:", cfg)
        model = train_one(U, I, Y, feats, **cfg)
        val = evaluate(model, users, feats, "val")
        sweep_log.append({**cfg, **val})
        print("  val:", val)
        if best is None or val["ndcg@10"] > best[1]["ndcg@10"]:
            best = (cfg, val, model)

    cfg, val, model = best
    two_tower.save(model, RECO_PATH, cfg["dim"])
    report = {"best_config": cfg, "val": val, "test_two_tower": evaluate(model, users, feats, "test"),
              "test_popularity": evaluate_popularity(users, feats, "test"), "sweep": sweep_log}
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "recommender_metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    print("Two-tower test :", report["test_two_tower"])
    print("Popularity test:", report["test_popularity"])
    print(f"Saved model to {RECO_PATH}")


if __name__ == "__main__":
    main()
