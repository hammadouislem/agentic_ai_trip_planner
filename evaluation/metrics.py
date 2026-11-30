"""Metrics: Recall@K / NDCG@K for ranking, and JSON validity / field accuracy / field F1 for extraction."""
import json
import math
import re

import numpy as np

FIELDS = ["destination", "days", "budget_dzd", "interests", "group"]


# ---------------- Ranking ----------------

def per_user_recall_ndcg(scores, targets, excluded, k=10):
    """Per-user Recall@k and NDCG@k arrays; seen items are masked out and never counted in the top-k.

    Users with no target are skipped. If fewer than k items remain after masking, the top list is shorter.
    """
    recalls, ndcgs = [], []
    for row, tgt, exc in zip(scores, targets, excluded):
        if not tgt:
            continue
        row = np.array(row, dtype=np.float64, copy=True)
        if exc:
            row[list(exc)] = -np.inf
        kk = min(k, len(row))
        top = np.argpartition(-row, kk - 1)[:kk]
        top = top[np.argsort(-row[top], kind="stable")]
        top = top[np.isfinite(row[top])]  # masked items are not recommendations
        hits = [1.0 if i in tgt else 0.0 for i in top]
        recalls.append(sum(hits) / len(tgt))
        dcg = sum(h / math.log2(r + 2) for r, h in enumerate(hits))
        idcg = sum(1 / math.log2(r + 2) for r in range(min(len(tgt), k)))
        ndcgs.append(dcg / idcg)
    return np.asarray(recalls), np.asarray(ndcgs)


def recall_ndcg_at_k(scores, targets, excluded, k=10):
    """Mean Recall@k and NDCG@k; `scores` is [users, items], seen items are masked out."""
    recalls, ndcgs = per_user_recall_ndcg(scores, targets, excluded, k)
    return {f"recall@{k}": float(np.mean(recalls)), f"ndcg@{k}": float(np.mean(ndcgs))}


# ---------------- Uncertainty ----------------

def bootstrap_ci(values, n_boot=10_000, alpha=0.05, seed=0):
    """Mean and percentile bootstrap (1 - alpha) CI of per-example values (Efron & Tibshirani, 1993)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    means = np.random.default_rng(seed).choice(v, (n_boot, len(v))).mean(1)
    return {"mean": float(v.mean()), "lo": float(np.quantile(means, alpha / 2)),
            "hi": float(np.quantile(means, 1 - alpha / 2)), "n": int(len(v))}


def paired_bootstrap(a, b, n_boot=10_000, seed=0):
    """Paired difference mean(a - b) with a 95% CI and a two-sided bootstrap p-value (same examples in a, b)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    keep = ~(np.isnan(a) | np.isnan(b))
    d = a[keep] - b[keep]
    if len(d) == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p": float("nan"), "n": 0}
    boots = np.random.default_rng(seed).choice(d, (n_boot, len(d))).mean(1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"diff": float(d.mean()), "lo": float(np.quantile(boots, 0.025)), "hi": float(np.quantile(boots, 0.975)),
            "p": float(min(p, 1.0)), "n": int(len(d))}


# ---------------- Extraction ----------------

def parse_json(text):
    """Return the first JSON object found in a model answer, or None if there is none / it is invalid."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _norm(field, value):
    """Normalise a field value so '4' == 4 and 'Batna ' == 'batna'."""
    if value is None:
        return None
    if field == "interests":
        vals = value if isinstance(value, list) else [value]
        return {str(v).strip().lower() for v in vals}
    if field in ("days", "budget_dzd"):
        text = str(value).replace(" ", "").replace(",", "").lower()
        try:
            return int(float(text[:-1]) * 1000) if text.endswith("k") else int(float(text))  # "1.5k" = 1500
        except ValueError:
            return str(value)
    return str(value).strip().lower()


def extraction_metrics(predictions, golds):
    """JSON validity, exact field accuracy and per-field F1 (set-based for the interests list)."""
    valid = 0
    stats = {f: {"tp": 0, "fp": 0, "fn": 0, "exact": 0} for f in FIELDS}
    for pred_text, gold in zip(predictions, golds):
        pred = parse_json(pred_text)
        valid += pred is not None
        pred = pred or {}
        for f in FIELDS:
            p, g, s = _norm(f, pred.get(f)), _norm(f, gold.get(f)), stats[f]
            s["exact"] += p == g
            if f == "interests":
                p, g = p or set(), g or set()
                s["tp"] += len(p & g); s["fp"] += len(p - g); s["fn"] += len(g - p)
            elif g is None:  # field absent from the request: predicting nothing is right, inventing a value is not
                s["fp"] += p is not None
            elif p is None:
                s["fn"] += 1
            elif p == g:
                s["tp"] += 1
            else:
                s["fp"] += 1; s["fn"] += 1
    n = max(len(golds), 1)
    out = {"json_validity": valid / n, "n": len(golds)}
    for f, s in stats.items():
        prec = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else 0.0
        rec = s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else 0.0
        out[f"{f}_accuracy"] = s["exact"] / n
        out[f"{f}_f1"] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    out["all_fields_accuracy"] = float(np.mean([out[f"{f}_accuracy"] for f in FIELDS]))
    out["macro_f1"] = float(np.mean([out[f"{f}_f1"] for f in FIELDS]))
    return out
