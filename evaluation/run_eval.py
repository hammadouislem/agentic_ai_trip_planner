"""Full-system evaluation on the test requests: full agent vs plain LLM, plus the ablation study.

Reported with uncertainty: every mean has a 95% bootstrap CI over requests, and each system is compared to the
full system with a paired bootstrap (same requests). The random-order ablation is averaged over N_SEEDS shuffles.
The plan_mode breakdown says who actually wrote each plan (LLM, scripted planner, or LLM-failed fallback).
"""
import argparse
import datetime as dt
import json
import platform

import pandas as pd

import config
from agent.graph import run_agent
from config import RESULTS, ROOT
from evaluation.metrics import bootstrap_ci, extraction_metrics, paired_bootstrap
from evaluation.plain_llm import plain_plan
from evaluation.plan_metrics import plan_metrics

SYSTEMS = {
    "full_system": {},
    "no_recommender": {"use_recommender": False},
    "no_rag": {"use_rag": False},
    "no_validator": {"use_validator": False},
}
ORDER = ["full_system", "no_recommender", "no_rag", "no_validator", "plain_llm"]
N_SEEDS = 5  # random shuffles for the no_recommender ablation
SUMMARY_COLS = ["constraint_satisfied", "feasible", "ok_budget", "ok_hours", "ok_daily_time", "ok_unknown_ids",
                "interest_match", "grounding", "tool_call_accuracy", "n_stops", "empty_days", "unknown_price_share",
                "unknown_hours_share", "latency_s"]
TESTED_COLS = ["constraint_satisfied", "interest_match", "grounding", "n_stops"]  # CIs + paired tests


def _row(req, name, state, seed=None):
    """One result row for one system on one request; constraints are checked against the GOLD preferences."""
    m = plan_metrics(state["plan"], req["gold"], state["latency_s"], state.get("tool_log"))
    return {"id": req["id"], "system": name, "seed": seed, "plan_mode": state.get("plan_mode"),
            "replan_loops": state.get("loops", 0), "plan": state["plan"], **m}


def evaluate_request(req, start_date):
    """Run every system on one request (the random ablation once per seed)."""
    full = run_agent(req["query"], start_date)
    prefs = full["prefs"]  # ablations reuse the same extraction so only the removed part changes
    rows = [_row(req, "full_system", full)]
    for name, flags in SYSTEMS.items():
        if name == "full_system":
            continue
        seeds = range(N_SEEDS) if name == "no_recommender" else [None]
        for seed in seeds:
            state = run_agent(req["query"], start_date, prefs=dict(prefs), seed=seed or 0, **flags)
            rows.append(_row(req, name, state, seed))
    plan, latency, mode = plain_plan(req["query"], prefs)
    rows.append({"id": req["id"], "system": "plain_llm", "seed": None, "plan_mode": mode, "replan_loops": 0,
                 "plan": plan, **plan_metrics(plan, req["gold"], latency)})
    return rows, full


def per_request(df):
    """One row per (system, request): seeds of the random ablation are averaged first."""
    num = df[["system", "id"] + SUMMARY_COLS].copy()
    num[SUMMARY_COLS] = num[SUMMARY_COLS].apply(pd.to_numeric, errors="coerce")
    return num.groupby(["system", "id"], as_index=False).mean()


def statistics(req_df):
    """Bootstrap CIs per system and paired differences vs the full system."""
    out = {"ci": {}, "vs_full_system": {}}
    full = req_df[req_df.system == "full_system"].set_index("id")
    for name in ORDER:
        sub = req_df[req_df.system == name].set_index("id")
        if sub.empty:
            continue
        out["ci"][name] = {c: bootstrap_ci(sub[c]) for c in TESTED_COLS}
        if name != "full_system":
            ids = full.index.intersection(sub.index)
            out["vs_full_system"][name] = {c: paired_bootstrap(full.loc[ids, c], sub.loc[ids, c]) for c in TESTED_COLS}
    return out


def stats_markdown(stats):
    """Markdown tables for the CIs and the paired tests."""
    fmt = lambda d: f"{d['mean']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"
    md = ["## 95% bootstrap CIs over requests", "", "| system | " + " | ".join(TESTED_COLS) + " |",
          "|---|" + "---|" * len(TESTED_COLS)]
    md += [f"| {n} | " + " | ".join(fmt(v[c]) for c in TESTED_COLS) + " |" for n, v in stats["ci"].items()]
    md += ["", "## Full system minus each system (paired bootstrap; p = two-sided)", "",
           "| system | " + " | ".join(TESTED_COLS) + " |", "|---|" + "---|" * len(TESTED_COLS)]
    md += [f"| {n} | " + " | ".join(f"{v[c]['diff']:+.3f} [{v[c]['lo']:+.3f}, {v[c]['hi']:+.3f}] p={v[c]['p']:.3f}"
                                     for c in TESTED_COLS) + " |" for n, v in stats["vs_full_system"].items()]
    return md


def run_metadata(args, n_requests):
    """What is needed to reproduce this run."""
    return {"date": dt.datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
            "llm_backend": config.LLM_BACKEND, "planner_mode": config.PLANNER_MODE, "base_model": config.BASE_MODEL,
            "use_mcp": config.USE_MCP, "lora": config.LORA_DIR.exists(), "recommender": config.RECO_PATH.exists(),
            "start_date": args.start_date, "n_requests": n_requests, "n_seeds_random": N_SEEDS}


def write_report(df, extraction, examples, meta):
    """Save raw rows, the summary table, statistics and a markdown report with good and bad examples."""
    req_df = per_request(df)
    summary = req_df.groupby("system")[SUMMARY_COLS].mean().reindex(ORDER).round(3)
    modes = pd.crosstab(df.system, df.plan_mode).reindex(ORDER).fillna(0).astype(int)
    stats = statistics(req_df)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_json(RESULTS / "system_eval_rows.json", orient="records", indent=1, force_ascii=False)
    summary.to_csv(RESULTS / "system_summary.csv")
    (RESULTS / "system_stats.json").write_text(json.dumps({"meta": meta, **stats}, indent=2), encoding="utf-8")
    md = ["# System evaluation", "", f"Run: `{json.dumps(meta)}`", "",
          "## Extraction on the test requests", "",
          "| metric | value |", "|---|---|", *[f"| {k} | {v:.3f} |" for k, v in extraction.items() if k != "n"],
          "", "## Who wrote the plans (plan_mode counts)", "",
          "`fallback` = the LLM produced no usable plan and the scripted planner wrote it; constraint metrics of "
          "those rows measure the scripted planner, not the LLM.", "", modes.to_markdown(), "",
          "## Full system vs plain LLM and ablations (means over requests)", "", summary.to_markdown(), "",
          *stats_markdown(stats), "",
          "## Example successes", *examples["success"], "", "## Example failures", *examples["failure"]]
    (RESULTS / "system_report.md").write_text("\n".join(md), encoding="utf-8")
    return summary, modes


def pick_examples(df, n=3):
    """A few successful and failed full-system plans with their validator errors."""
    full = df[df.system == "full_system"]
    fmt = lambda r: f"- **{r.id}** ({r.plan_mode}, {r.replan_loops} replans): " + \
        (" / ".join(r.errors) if r.errors else json.dumps(r.plan["days"][0]["stops"], ensure_ascii=False)[:300])
    plain = df[(df.system == "plain_llm") & ~df.constraint_satisfied]
    return {"success": [fmt(r) for r in full[full.constraint_satisfied].head(n).itertuples()],
            "failure": [fmt(r) for r in full[~full.constraint_satisfied].head(n).itertuples()] +
                       [f"- plain_llm {fmt(r)[2:]}" for r in plain.head(n).itertuples()]}


def main():
    """Run all requests, print the summary table and write evaluation/results/system_report.md."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--start_date", default=None, help="YYYY-MM-DD (default: in 2 days, inside the forecast window)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--requests", default=str(ROOT / "evaluation" / "test_requests.json"))
    args = ap.parse_args()
    with open(args.requests, encoding="utf-8") as f:
        requests_ = json.load(f)
    requests_ = requests_[:args.limit] if args.limit else requests_
    rows, preds = [], []
    for req in requests_:
        print(f"[{req['id']}] {req['query'][:70]}")
        r, full = evaluate_request(req, args.start_date)
        rows += r
        preds.append(json.dumps(full["prefs"]))
    extraction = extraction_metrics(preds, [r["gold"] for r in requests_])
    df = pd.DataFrame(rows)
    summary, modes = write_report(df, extraction, pick_examples(df), run_metadata(args, len(requests_)))
    print("\nExtraction:", {k: round(v, 3) for k, v in extraction.items()})
    print("\nplan_mode counts:\n" + modes.to_string())
    print("\n" + summary.to_string())
    print(f"\nReport: {RESULTS / 'system_report.md'}")


if __name__ == "__main__":
    main()
