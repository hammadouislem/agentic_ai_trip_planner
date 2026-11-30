"""Plain-Python plan checks (no AI): known places, opening hours, daily time <= 10 h, total cost <= budget.

Hours and prices come from open data and are often unknown (null). Unknown values are never invented:
the matching check is skipped for that stop and the stop is listed by unverified() instead.
"""
from agent.tools import catalog, get_distance
from config import DAY_RADIUS_KM, DAY_START, GROUP_SIZE, MAX_DAY_HOURS, TRANSPORT_DZD_PER_KM


def to_min(hhmm):
    """'09:30' -> 570 minutes after midnight."""
    h, m = str(hhmm).strip().split(":")
    return int(h) * 60 + int(m)


def to_hhmm(minutes):
    """570 -> '09:30'."""
    minutes = int(round(minutes))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def opening_window(place):
    """(open, close) in minutes; unknown hours fall back to the planning day itself (no claim about the place)."""
    if not place.get("opening_hours"):
        return to_min(DAY_START), to_min(DAY_START) + int(MAX_DAY_HOURS * 60)
    o, c = place["opening_hours"].split("-")
    return to_min(o), to_min(c)


def price(i):
    """Known entry/meal price per person, or 0 when no source gives one (see unverified())."""
    return catalog()[i].get("price_dzd") or 0


def leg(a, b):
    """Travel (hours, km) between two attraction ids."""
    d = get_distance(a, b)
    return d.get("travel_h", 0.0), d.get("km", 0.0)


def day_stats(stops):
    """Visit hours, travel hours and transport km of one day's ordered stops (known ids only)."""
    ids = [s["id"] for s in stops if s.get("id") in catalog()]
    visit = sum(catalog()[i]["visit_duration_h"] for i in ids)
    legs = [leg(a, b) for a, b in zip(ids, ids[1:])]
    return visit, sum(l[0] for l in legs), sum(l[1] for l in legs)


def plan_cost(plan, group):
    """Known cost in DZD = known entry/meal prices x group size + transport km x rate (unknown prices count 0)."""
    size = GROUP_SIZE.get(group, 1)
    total = 0.0
    for day in plan.get("days", []):
        stops = day.get("stops", [])
        total += sum(price(s["id"]) * size for s in stops if s.get("id") in catalog())
        total += day_stats(stops)[2] * TRANSPORT_DZD_PER_KM
    return round(total)


def check_hours(day_no, stops):
    """Errors for stops outside opening hours or overlapping the previous stop + travel."""
    errors, prev_end, prev_id = [], None, None
    for s in stops:
        place = catalog().get(s.get("id"))
        if not place:
            continue
        try:
            start = to_min(s.get("start", ""))
        except ValueError:
            errors.append(f"Day {day_no}: {s['id']} has no valid start time (use HH:MM).")
            continue
        end = start + place["visit_duration_h"] * 60
        open_m, close_m = opening_window(place)
        if place.get("opening_hours") and (start < open_m or end > close_m):
            errors.append(f"Day {day_no}: {place['name']} ({s['id']}) planned {to_hhmm(start)}-{to_hhmm(end)} "
                          f"but open {place['opening_hours']}.")
        if prev_end is not None:
            arrival = prev_end + leg(prev_id, s["id"])[0] * 60
            if start < arrival - 1:
                errors.append(f"Day {day_no}: {s['id']} starts at {to_hhmm(start)} but you can only arrive "
                              f"at {to_hhmm(arrival)} after {prev_id}.")
        prev_end, prev_id = end, s["id"]
    return errors


def validate(plan, prefs):
    """Return a list of human-readable errors (empty list = plan is valid)."""
    errors, used = [], set()
    days = plan.get("days", []) if isinstance(plan, dict) else []
    if len(days) != prefs["days"]:
        errors.append(f"Plan has {len(days)} days but the trip lasts {prefs['days']} days.")
    for i, day in enumerate(days, start=1):
        stops = day.get("stops", [])
        for s in stops:
            if s.get("id") not in catalog():
                errors.append(f"Day {i}: unknown attraction id '{s.get('id')}' (use ids from the catalog).")
            elif s["id"] in used:
                errors.append(f"Day {i}: {s['id']} is already visited on another day.")
            used.add(s.get("id"))
        errors += check_hours(i, stops)
        known = [s["id"] for s in stops if s.get("id") in catalog()]
        far = [x for x in known[1:] if leg(known[0], x)[1] > DAY_RADIUS_KM]
        if far:
            errors.append(f"Day {i}: {far} are more than {DAY_RADIUS_KM} km from {known[0]}; keep one area per day.")
        visit_h, travel_h, _ = day_stats(stops)
        if visit_h + travel_h > MAX_DAY_HOURS:
            errors.append(f"Day {i}: {visit_h:.1f} h of visits + {travel_h:.1f} h of travel exceeds "
                          f"{MAX_DAY_HOURS:.0f} h; remove a stop.")
    cost = plan_cost(plan, prefs["group"]) if days else 0
    if cost > prefs["budget_dzd"]:
        errors.append(f"Total cost {cost} DZD exceeds the budget of {prefs['budget_dzd']} DZD; "
                      f"drop expensive stops (food or guided excursions).")
    return errors


def unverified(plan):
    """Planned stops whose price or opening hours are not in any open source, so those checks could not run."""
    ids = [s["id"] for d in plan.get("days", []) for s in d.get("stops", []) if s.get("id") in catalog()]
    return {"unknown_price": [i for i in ids if catalog()[i].get("price_dzd") is None],
            "unknown_hours": [i for i in ids if not catalog()[i].get("opening_hours")]}
