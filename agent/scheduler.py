"""Deterministic scheduling helpers: time a day's stops, and a greedy fallback planner."""
from agent.tools import catalog
from agent.validator import day_stats, leg, opening_window, price, to_hhmm, to_min
from config import DAY_RADIUS_KM, DAY_START, GROUP_SIZE, MAX_DAY_HOURS, MAX_STOPS_PER_DAY, TRANSPORT_DZD_PER_KM


def order_nearest(ids):
    """Reorder ids with a nearest-neighbour tour starting from the first one."""
    if len(ids) < 3:
        return list(ids)
    rest, tour = list(ids[1:]), [ids[0]]
    while rest:
        nxt = min(rest, key=lambda b: leg(tour[-1], b)[1])
        tour.append(nxt)
        rest.remove(nxt)
    return tour


def schedule_day(ids, notes=None):
    """Assign start times in order (wait for opening, add travel); drop stops that cannot fit."""
    stops, clock, prev = [], to_min(DAY_START), None
    for i in ids:
        place = catalog()[i]
        open_m, close_m = opening_window(place)
        arrival = clock + (leg(prev, i)[0] * 60 if prev else 0)
        start = max(arrival, open_m)
        if place["category"] == "food":
            start = max(start, to_min("12:00"))  # meals at lunch time or later
        start = int(-(-start // 15) * 15)  # round up to the next quarter hour
        end = start + place["visit_duration_h"] * 60
        if end > close_m:
            continue
        stops.append({"id": i, "start": to_hhmm(start), "note": (notes or {}).get(i, "")})
        clock, prev = end, i
    return stops


def stop_cost(i, size):
    """Known entry/meal price of one stop for the whole group (0 when no source gives a price)."""
    return price(i) * size


def fits(day_ids, cand, remaining_budget, size, rainy):
    """True if adding `cand` keeps the day within hours, stop count, budget and weather rules."""
    place = catalog()[cand]
    if rainy and not place.get("indoor"):
        return False
    if day_ids and leg(day_ids[0], cand)[1] > DAY_RADIUS_KM:
        return False
    if len(day_ids) >= MAX_STOPS_PER_DAY or (place["category"] == "food" and
                                             any(catalog()[d]["category"] == "food" for d in day_ids)):
        return False
    ids = order_nearest(day_ids + [cand])
    visit, travel, km = day_stats([{"id": i} for i in ids])
    cost = sum(stop_cost(i, size) for i in ids) + km * TRANSPORT_DZD_PER_KM
    return visit + travel <= MAX_DAY_HOURS - 0.5 and cost <= remaining_budget


def greedy_plan(prefs, ranked_ids, notes=None, rainy_days=(), exclude=()):
    """Fill each day with the best-ranked unused places that fit time, budget and weather."""
    size = GROUP_SIZE.get(prefs["group"], 1)
    remaining, used, days = prefs["budget_dzd"], set(exclude), []
    for d in range(prefs["days"]):
        day_budget = remaining / (prefs["days"] - d)
        day_ids = []
        for cand in ranked_ids:
            if cand not in used and cand in catalog() and fits(day_ids, cand, day_budget, size, d + 1 in rainy_days):
                day_ids.append(cand)
        stops = schedule_day(order_nearest(day_ids), notes)
        used.update(s["id"] for s in stops)
        _, _, km = day_stats(stops)
        remaining -= sum(stop_cost(s["id"], size) for s in stops) + km * TRANSPORT_DZD_PER_KM
        days.append({"day": d + 1, "stops": stops})
    return {"days": days}


def fill_missing_times(plan):
    """Give a start time to LLM stops that lack one, keeping the LLM's order."""
    for day in plan.get("days", []):
        stops = [s for s in day.get("stops", []) if isinstance(s, dict) and s.get("id") in catalog()]
        if any(":" not in str(s.get("start", "")) for s in stops):
            notes = {s["id"]: s.get("note", "") for s in stops}
            day["stops"] = schedule_day([s["id"] for s in stops], notes)
    return plan
