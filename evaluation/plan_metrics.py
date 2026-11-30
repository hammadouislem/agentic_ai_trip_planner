"""Plan-level metrics: constraint satisfaction, feasibility per check, interest match, grounding, tool accuracy."""
import re

from agent.tools import catalog
from agent.validator import unverified, validate
from config import DOCS

CHECKS = {"unknown_ids": "unknown attraction", "hours": ["but open", "arrive", "start time"],
          "daily_time": "of travel", "budget": "the budget", "day_count": "days but", "duplicates": "already visited", "one_area_per_day": "one area per day"}


def _doc_words(place_id):
    """Content words of a place's fact sheet."""
    path = DOCS / f"{place_id}.txt"
    return set(re.findall(r"\w{4,}", path.read_text(encoding="utf-8").lower())) if path.exists() else set()


def grounding(plan):
    """Share of stops whose note mostly uses words from that place's RAG fact sheet."""
    stops = [s for d in plan["days"] for s in d["stops"] if s.get("id") in catalog()]
    if not stops:
        return 0.0
    grounded = 0
    for s in stops:
        words = set(re.findall(r"\w{4,}", str(s.get("note", "")).lower()))
        grounded += bool(words) and len(words & _doc_words(s["id"])) / len(words) >= 0.5
    return grounded / len(stops)


def check_flags(errors):
    """For each check, True when no error of that kind was raised."""
    def hit(keys):
        """True if any error message contains one of the keys."""
        keys = keys if isinstance(keys, list) else [keys]
        return any(k in e for e in errors for k in keys)
    return {f"ok_{name}": not hit(keys) for name, keys in CHECKS.items()}


def plan_metrics(plan, prefs, latency_s=0.0, tool_log=None):
    """All metrics for one plan; the validator is always used here, even when ablated in the agent."""
    errors = validate(plan, prefs)
    stops = [s for d in plan["days"] for s in d["stops"]]
    known = [s for s in stops if s.get("id") in catalog()]
    log = tool_log or []
    unv = unverified(plan)
    return {
        # share of planned stops whose price / hours are missing from open data (their checks could not run)
        "unknown_price_share": len(unv["unknown_price"]) / max(len(known), 1),
        "unknown_hours_share": len(unv["unknown_hours"]) / max(len(known), 1),
        "constraint_satisfied": not errors,
        "n_errors": len(errors),
        **check_flags(errors),
        "feasible": not errors and len(known) > 0,
        "n_stops": len(stops),
        "empty_days": sum(not d["stops"] for d in plan["days"]),
        "interest_match": sum(catalog()[s["id"]]["category"] in prefs["interests"] for s in known) / max(len(known), 1),
        "grounding": grounding(plan),
        "tool_calls": len(log),
        "tool_call_accuracy": sum(c["valid"] for c in log) / len(log) if log else None,
        "latency_s": latency_s,
        "errors": errors,
    }
