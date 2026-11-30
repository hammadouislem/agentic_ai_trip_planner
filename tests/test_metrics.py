"""Ranking, extraction and uncertainty metrics."""
import json
import math

import numpy as np

from evaluation.metrics import (bootstrap_ci, extraction_metrics, paired_bootstrap, per_user_recall_ndcg,
                                recall_ndcg_at_k)


def test_recall_ndcg_perfect_and_second_rank():
    scores = np.array([[0.9, 0.1, 0.5], [0.1, 0.5, 0.9]])
    m = recall_ndcg_at_k(scores, [{0}, {1}], [set(), set()], k=2)
    assert m["recall@2"] == 1.0
    assert math.isclose(m["ndcg@2"], (1.0 + 1 / math.log2(3)) / 2)


def test_masked_items_are_never_recommended():
    # 3 items, 2 masked: only one real recommendation even with k = 2, and no crash
    rec, nd = per_user_recall_ndcg(np.array([[5.0, 4.0, 1.0]]), [{2}], [{0, 1}], k=2)
    assert rec[0] == 1.0 and nd[0] == 1.0


def test_extraction_metrics_null_gold_is_correct_when_predicted_null():
    gold = {"destination": "Oran", "days": None, "budget_dzd": None, "interests": [], "group": None}
    good = json.dumps({"destination": "Oran", "days": None, "budget_dzd": None, "interests": [], "group": None})
    hallucinated = json.dumps({"destination": "Oran", "days": 3, "budget_dzd": 30000, "interests": [], "group": "solo"})
    assert extraction_metrics([good], [gold])["all_fields_accuracy"] == 1.0
    bad = extraction_metrics([hallucinated], [gold])
    assert bad["days_accuracy"] == 0.0 and bad["days_f1"] == 0.0


def test_extraction_metrics_k_budget():
    gold = {"destination": "Oran", "days": 2, "budget_dzd": 1500, "interests": ["food"], "group": "solo"}
    pred = json.dumps({**gold, "budget_dzd": "1.5k"})
    assert extraction_metrics([pred], [gold])["budget_dzd_accuracy"] == 1.0


def test_bootstrap_ci_contains_mean_and_is_degenerate_for_constants():
    ci = bootstrap_ci([0, 1, 1, 0, 1, 1, 1, 0])
    assert ci["lo"] <= ci["mean"] <= ci["hi"]
    const = bootstrap_ci([0.5] * 10)
    assert const["lo"] == const["hi"] == 0.5


def test_paired_bootstrap_detects_clear_difference():
    a, b = np.ones(30), np.zeros(30)
    res = paired_bootstrap(a, b)
    assert res["diff"] == 1.0 and res["p"] < 0.01
    assert paired_bootstrap(a, a)["p"] == 1.0
