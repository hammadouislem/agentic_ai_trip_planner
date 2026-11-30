"""Checks dynamic re-planning: only the affected day changes, rain days become indoor, closed sites disappear,
budget cuts are met, and the affected day is not simply emptied (emptied_day_rate, stops_kept_ratio)."""
import json

from agent.graph import run_agent
from agent.replan import replan
from agent.tools import catalog
from agent.validator import plan_cost
from config import RESULTS, ROOT


def affected_days(plan, ev, prefs):
    """Days the event is allowed to change, derived from the ORIGINAL plan (not from what replan touched)."""
    if ev["type"] == "rain":
        return {ev["day"] or 1}
    if ev["type"] == "closed":
        return {d["day"] for d in plan["days"] if any(s["id"] == ev["site"] for s in d["stops"])}
    return {max(plan["days"], key=lambda d: plan_cost({"days": [d]}, prefs["group"]))["day"]}  # budget


def check_event(plan, prefs, event):
    """Apply one event; verify locality, the event rule, and that the affected day was not just emptied."""
    new, changes, ev = replan(plan, event, prefs)
    touched = [d_new["day"] for d_old, d_new in zip(plan["days"], new["days"]) if d_old != d_new]
    allowed = affected_days(plan, ev, prefs)
    ok_local = set(touched) <= allowed
    if ev["type"] == "rain" and ev["day"] and ev["day"] <= len(new["days"]):
        ok_rule = all(catalog()[s["id"]].get("indoor") for s in new["days"][ev["day"] - 1]["stops"])
    elif ev["type"] == "closed" and ev["site"]:
        ok_rule = all(s["id"] != ev["site"] for d in new["days"] for s in d["stops"])
    elif ev["type"] == "budget" and ev["budget"]:
        ok_rule = plan_cost(new, prefs["group"]) <= ev["budget"]
    else:
        ok_rule = False  # event not understood
    before = {d: len(plan["days"][d - 1]["stops"]) for d in allowed if 1 <= d <= len(plan["days"])}
    after = {d: len(new["days"][d - 1]["stops"]) for d in before}
    return {"event": event, "parsed": ev, "days_changed": touched, "allowed_days": sorted(allowed),
            "only_affected_day": ok_local, "rule_respected": ok_rule,
            # a rule is trivially respected by an empty day, so report how much of the day survived
            "emptied_day": any(before[d] > 0 and after[d] == 0 for d in before),
            "stops_kept_ratio": sum(after.values()) / max(sum(before.values()), 1), "changes": changes}


def main():
    """Run rain / closure events on the first 10 test requests and save the results."""
    with open(ROOT / "evaluation" / "test_requests.json", encoding="utf-8") as f:
        reqs = json.load(f)[:10]
    results = []
    for req in reqs:
        state = run_agent(req["query"])
        plan, prefs = state["plan"], state["prefs"]
        first_stop = next((s["id"] for d in plan["days"] for s in d["stops"]), None)
        cost = plan_cost(plan, prefs["group"])
        events = [f"rain on day {min(2, prefs['days'])}"] + ([f"{first_stop} closed"] if first_stop else [])
        events += [f"budget cut to {int(cost * 0.7)} DZD"] if cost >= 2000 else []
        for ev in events:
            r = check_event(plan, prefs, ev)
            results.append({"id": req["id"], **r})
            print(f"[{req['id']}] {ev}: local={r['only_affected_day']} rule={r['rule_respected']} | {r['changes'][:2]}")
    n = len(results)
    summary = {"events": n, "only_affected_day": sum(r["only_affected_day"] for r in results) / n,
               "rule_respected": sum(r["rule_respected"] for r in results) / n,
               "emptied_day_rate": sum(r["emptied_day"] for r in results) / n,
               "mean_stops_kept_ratio": sum(r["stops_kept_ratio"] for r in results) / n,
               "by_type": {t: sum(r["parsed"]["type"] == t for r in results) for t in ("rain", "closed", "budget")}}
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "replan_eval.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2, ensure_ascii=False)
    print(summary)


if __name__ == "__main__":
    main()
