"""Dynamic re-planning: replan(plan, event) rebuilds only the affected day(s) and reports what changed."""
import copy
import re

from agent import recommender, scheduler
from agent.tools import catalog
from agent.validator import plan_cost
from config import GROUP_SIZE

DAY_PATTERNS = [r"day\s*(\d+)", r"jour\s*(\d+)", r"(\d+)(?:st|nd|rd|th)?\s*day", r"اليوم\s*(\d+)", r"nhar\s*(\d+)"]


def parse_event(event, plan):
    """Return {'type': rain|closed|budget, 'day': int|None, 'site': id|None, 'budget': int|None}."""
    low = event.lower()
    day = next((int(m.group(1)) for p in DAY_PATTERNS if (m := re.search(p, low))), None)
    # whole-token id match (so "timgad" does not match "timgad_museum"), longest id or name wins
    hits = [(max(len(i) if re.search(rf"(?<!\w){re.escape(i)}(?!\w)", low) else 0,
                 len(p["name"]) if p["name"].lower() in low else 0), i) for i, p in catalog().items()]
    best = max(hits, default=(0, None))
    site = best[1] if best[0] else None
    if site is None:  # match on a distinctive word of the name, e.g. "timgad closed"
        planned = sorted({s["id"] for d in plan["days"] for s in d["stops"] if s.get("id") in catalog()})
        site = next((i for i in planned if any(w in low for w in re.findall(r"\w{5,}", catalog()[i]["name"].lower()))), None)
    amount = re.search(r"(\d[\d ]{3,})", low)
    if any(w in low for w in ["rain", "pluie", "storm", "مطر", "ch'ta", "chta"]):
        kind = "rain"
    elif any(w in low for w in ["budget", "cost", "money", "ميزانية", "overrun"]):
        kind = "budget"
    else:
        kind = "closed"
    return {"type": kind, "day": day, "site": site,
            "budget": int(amount.group(1).replace(" ", "")) if amount else None}


def _used_ids(plan, skip_day=None):
    """Ids already scheduled on days other than skip_day."""
    return {s["id"] for d in plan["days"] if d["day"] != skip_day for s in d["stops"]}


def _rebuild_day(plan, day_no, prefs, keep, exclude, indoor_only):
    """Re-schedule one day with `keep` stops + best alternatives from the recommender."""
    ranked = [i for i, _ in recommender.rank(prefs, k=40)[0]]
    pool = keep + [i for i in ranked if i not in keep and i not in exclude
                   and (not indoor_only or catalog()[i].get("indoor"))]
    size = GROUP_SIZE.get(prefs["group"], 1)
    spent_elsewhere = plan_cost({"days": [d for d in plan["days"] if d["day"] != day_no]}, prefs["group"])
    budget, day_ids = prefs["budget_dzd"] - spent_elsewhere, []
    target = max(len(keep), len(plan["days"][day_no - 1]["stops"]))
    for cand in pool:
        if len(day_ids) < target and scheduler.fits(day_ids, cand, budget, size, indoor_only):
            day_ids.append(cand)
    notes = {s["id"]: s.get("note", "") for s in plan["days"][day_no - 1]["stops"]}
    return scheduler.schedule_day(scheduler.order_nearest(day_ids), notes)


def replan(plan, event, prefs):
    """Apply an event ('rain on day 2', 'Timgad closed', 'budget cut to 20000') and return (new_plan, changes)."""
    ev, new = parse_event(event, plan), copy.deepcopy(plan)
    if ev["type"] == "budget" and ev["budget"]:
        prefs = {**prefs, "budget_dzd": ev["budget"]}
    if ev["type"] == "closed" and ev["site"]:
        days = [d["day"] for d in plan["days"] if any(s["id"] == ev["site"] for s in d["stops"])]
    elif ev["type"] == "budget":
        days = [max(plan["days"], key=lambda d: plan_cost({"days": [d]}, prefs["group"]))["day"]]
    else:
        days = [ev["day"] or 1]
    for day_no in [d for d in days if 1 <= d <= len(new["days"])]:
        stops = [s["id"] for s in new["days"][day_no - 1]["stops"] if s.get("id") in catalog()]  # unknown ids dropped
        exclude = _used_ids(new, day_no) | ({ev["site"]} if ev["site"] else set())
        if ev["type"] == "rain":
            keep = [i for i in stops if catalog()[i].get("indoor")]
        elif ev["type"] == "budget":  # drop the most expensive stop
            keep = sorted(stops, key=lambda i: catalog()[i].get("price_dzd") or 0)[:-1]
            exclude |= set(stops) - set(keep)
        else:
            keep = [i for i in stops if i != ev["site"]]
        new["days"][day_no - 1]["stops"] = _rebuild_day(new, day_no, prefs, keep, exclude, ev["type"] == "rain")
    return new, diff_plans(plan, new), ev


def diff_plans(old, new):
    """Human-readable list of removed / added / re-timed stops per day."""
    changes = []
    for d_old, d_new in zip(old["days"], new["days"]):
        o = {s["id"]: s["start"] for s in d_old["stops"]}
        n = {s["id"]: s["start"] for s in d_new["stops"]}
        name = lambda i: catalog()[i]["name"]
        changes += [f"Day {d_new['day']}: removed {name(i)}" for i in o if i not in n]
        changes += [f"Day {d_new['day']}: added {name(i)} at {n[i]}" for i in n if i not in o]
        changes += [f"Day {d_new['day']}: {name(i)} moved {o[i]} -> {n[i]}" for i in n if i in o and o[i] != n[i]]
    return changes or ["No change was needed."]
