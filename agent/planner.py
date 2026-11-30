"""Node 4/6 planner. select mode: the LLM picks places under constrained decoding and the scheduler times them;
react mode: ReAct loop (Thought -> Action -> Observation) that calls MCP tools and writes the plan JSON."""
import datetime as dt
import inspect
import json
import re

from agent import llm, scheduler, tools
from agent.mcp_client import TOOL_NAMES, call_tool
from agent.tools import catalog
from config import PLANNER_MODE
from evaluation.metrics import parse_json

MAX_STEPS = 5
# real signatures plus one example call per tool: a small model copies a single shared example into every tool
EXAMPLE_ARGS = {"get_weather": {"city": "Algiers", "date": "2026-05-01"},
                "get_distance": {"place_a": "<candidate id>", "place_b": "<candidate id>"},
                "get_attraction": {"id": "<candidate id>"}}
TOOL_SPECS = "\n".join(f"- {n}({', '.join(inspect.signature(getattr(tools, n)).parameters)}): "
                       f"{getattr(tools, n).__doc__.splitlines()[0]}\n"
                       f"  Action: {n}\n  Action Input: {json.dumps(EXAMPLE_ARGS[n])}" for n in TOOL_NAMES)
SYSTEM = f"""You are an expert travel planner for Algeria. Build a day-by-day itinerary using ONLY ids from the candidate list.
Rules: respect opening hours, at most 4 stops and 10 hours per day, stops of a day within 60 km of each other,
stay within the budget (price x group size), lunch stops after 12:00, never repeat a place.
Tools (use these exact argument names):
{TOOL_SPECS}
Use this exact format:
Thought: what you need to check
Action: one tool name
Action Input: a JSON object with exactly that tool's argument names (see the examples above)
(you will receive an Observation, then continue)
The candidate list already gives price, hours and duration: use at most 2 tool calls, then answer.
Always refer to places by their id (first column of the candidate list), never by their name.
When ready, finish with:
Final Answer: {{"days": [{{"day": 1, "stops": [{{"id": "<candidate id>", "start": "HH:MM", "note": "short tip"}}]}}]}}"""


def describe(i):
    """One compact catalog line for the prompt."""
    p = catalog()[i]
    price = "price unknown" if p.get("price_dzd") is None else "free" if p["price_dzd"] == 0 else f"{p['price_dzd']} DZD"
    return (f"{i} | {p['name']} | {p['city']} | {p['category']} | {price} | {p.get('opening_hours') or 'hours unknown'} | "
            f"{p['visit_duration_h']}h | {'indoor' if p.get('indoor') else 'outdoor'}")


def build_user_prompt(prefs, ranked, facts, start_date, errors=None, previous=None):
    """Task description: preferences, ranked candidates, RAG facts and (when re-planning) validator errors."""
    parts = [f"Trip preferences: {json.dumps(prefs, ensure_ascii=False)}. First day: {start_date}.",
             "Candidates (best first): id | name | city | category | price | hours | duration | setting",
             *[describe(i) for i, _ in ranked]]
    if facts:
        parts += ["Facts from the knowledge base:", *[f"- {t}" for v in facts.values() for t in v[:1]]]
    if errors:
        parts += ["Your previous plan:", json.dumps(previous), "The validator found these errors, fix them all:",
                  *[f"- {e}" for e in errors]]
    return "\n".join(parts)


def parse_action(text):
    """Extract (tool, args) from a ReAct step, or None if the step has no action."""
    m = re.search(r"Action:\s*(\w+)\s*Action Input:\s*(\{.*?\})", text, re.S)
    if not m:
        return None
    try:
        return m.group(1), json.loads(m.group(2))
    except json.JSONDecodeError:
        return m.group(1), None


def finalize(plan, prefs, facts):
    """Keep known ids, fill missing times, pad/trim to the trip length and add RAG notes to empty notes."""
    days = [d for d in plan.get("days", []) if isinstance(d, dict)][:prefs["days"]]
    while len(days) < prefs["days"]:
        days.append({"day": len(days) + 1, "stops": []})
    by_name = {p["name"].strip().lower(): i for i, p in catalog().items()}  # small models often write names, not ids
    for n, d in enumerate(days, start=1):
        d["day"] = n
        d["stops"] = [s for s in d.get("stops", []) if isinstance(s, dict) and s.get("id")]
        for s in d["stops"]:
            s["id"] = s["id"] if s["id"] in catalog() else by_name.get(str(s["id"]).strip().lower(), s["id"])
        for s in d["stops"]:
            if not s.get("note") and facts and facts.get(s["id"]):
                s["note"] = facts[s["id"]][0]
    return scheduler.fill_missing_times({"days": days})


HEAVY_KEYS = {"sources", "reviews", "description", "description_ar", "match_note", "n_reviews", "rating",
              "fee_charged", "kind", "wikidata", "wikipedia", "osm_id", "image"}


def compact(obs):
    """Observation as the model sees it: no provenance/text fields (full records flood a small model's context)."""
    return {k: v for k, v in obs.items() if k not in HEAVY_KEYS} if isinstance(obs, dict) else obs


def react_plan(prefs, ranked, facts, start_date, errors=None, previous=None):
    """Run the LLM ReAct loop; returns (plan or None, trace, tool_log)."""
    user = build_user_prompt(prefs, ranked, facts, start_date, errors, previous)
    scratch, trace, log = "", [], []
    for _ in range(MAX_STEPS):
        step = llm.chat(SYSTEM, user, use_adapter=False, max_new_tokens=900, prefix=scratch, stop=["Observation:"])
        scratch += step
        trace.append(step.strip())
        if "Final Answer:" in step:
            break
        action = parse_action(step)
        if action is None:
            break
        obs = json.dumps(compact(call_tool(action[0], action[1], log)), ensure_ascii=False)
        scratch += f"\nObservation: {obs}\n"
        trace.append(f"Observation: {obs}")
    if "Final Answer:" not in scratch:  # step budget used up on tool calls: make the model answer now
        scratch += (f"\nThought: I have enough information. I will write the itinerary with candidate ids "
                    f"(first column, e.g. \"{ranked[0][0]}\"), not names.\nFinal Answer:")
        step = llm.chat(SYSTEM, user, use_adapter=False, max_new_tokens=900, prefix=scratch)
        scratch += step
        trace.append("Final Answer:" + step.strip())
    plan = parse_json(scratch.rsplit("Final Answer:", 1)[1])
    return (finalize(plan, prefs, facts) if plan else None), trace, log


def scripted_plan(prefs, ranked, facts, start_date, exclude=()):
    """Tool-using planner without an LLM: weather per day + attraction lookups, then greedy scheduling."""
    trace, log, rainy = [], [], set()
    for d in range(prefs["days"]):
        date = (dt.date.fromisoformat(start_date) + dt.timedelta(days=d)).isoformat()
        trace.append(f"Thought: check the weather on day {d + 1}. Action: get_weather({prefs['destination']}, {date})")
        w = call_tool("get_weather", {"city": prefs["destination"], "date": date}, log)
        trace.append(f"Observation: {w}")
        if w.get("rain"):
            rainy.add(d + 1)
    for i, _ in ranked[:3]:
        call_tool("get_attraction", {"id": i}, log)
    notes = {i: v[0] for i, v in (facts or {}).items() if v}
    pool = [i for i, _ in ranked]
    if rainy:  # the top-k list is mostly outdoor places; let rainy days reach the indoor ones further down
        from agent import recommender
        pool += [i for i, _ in recommender.rank(prefs, k=40)[0] if i not in pool and catalog()[i].get("indoor")]
    plan = scheduler.greedy_plan(prefs, pool, notes, rainy, exclude)
    trace.append(f"Thought: scheduled the best-ranked places that fit hours, budget and weather (rain on {sorted(rainy)}).")
    return plan, trace, log


SELECT_CHARS = "Day0123456789:, \n"  # everything the select answer may contain
SELECT_SYSTEM = """You are an expert travel planner for Algeria. Choose which candidate places to visit on each day.
Prefer places that match the traveller's interests, keep each day in one area, visit indoor places on rainy days,
use at most 4 places per day and never repeat a place. Answer with one line per day and candidate NUMBERS only:
Day 1: 3, 1, 7
Day 2: 2, 5"""


def weather_days(prefs, start_date, log, trace):
    """Call get_weather (MCP) for each trip day; returns the set of rainy day numbers."""
    rainy = set()
    for d in range(prefs["days"]):
        date = (dt.date.fromisoformat(start_date) + dt.timedelta(days=d)).isoformat()
        w = call_tool("get_weather", {"city": prefs["destination"], "date": date}, log)
        trace.append(f"Action: get_weather({prefs['destination']}, {date}) -> Observation: {compact(w)}")
        if w.get("rain"):
            rainy.add(d + 1)
    return rainy


def select_prompt(prefs, ranked, facts, start_date, rainy, errors=None):
    """Numbered candidates + weather + (when re-planning) validator errors."""
    parts = [f"Trip: {prefs['days']} days in {prefs['destination']}, interests {prefs['interests']}, "
             f"group {prefs['group']}, budget {prefs['budget_dzd']} DZD, first day {start_date}.",
             f"Rainy days: {sorted(rainy) or 'none'}.",
             "Candidates (number | name | city | category | price | hours | duration | setting):",
             *[f"{n} | {describe(i).split(' | ', 1)[1]}" for n, (i, _) in enumerate(ranked, start=1)]]
    if facts:
        parts += ["Facts:", *[f"- {t[:200]}" for v in facts.values() for t in v[:1]]]
    if errors:
        parts += ["The previous plan had these problems, avoid them:", *[f"- {e}" for e in errors]]
    return "\n".join(parts)


def parse_selection(text, ranked, n_days):
    """'Day 1: 3, 1\\nDay 2: 5' -> [[id3, id1], [id5]]; unknown numbers and repeats are dropped."""
    days, used = [[] for _ in range(n_days)], set()
    for m in re.finditer(r"Day\s*(\d+)\s*:\s*([\d,\s]*?)(?=Day|\Z)", text):
        d = int(m.group(1))
        if not 1 <= d <= n_days:
            continue
        for num in re.findall(r"\d+", m.group(2)):
            k = int(num) - 1
            if 0 <= k < len(ranked) and ranked[k][0] not in used:
                days[d - 1].append(ranked[k][0])
                used.add(ranked[k][0])
    return days


def enforce(prefs, chosen_days, rainy, notes):
    """Keep the LLM's choices in its order, dropping only stops that break time, area, budget or weather rules."""
    size = scheduler.GROUP_SIZE.get(prefs["group"], 1)
    remaining, days, dropped = prefs["budget_dzd"], [], []
    for d, chosen in enumerate(chosen_days):
        day_budget, day_ids = remaining / (prefs["days"] - d), []
        for cand in chosen:
            (day_ids.append if scheduler.fits(day_ids, cand, day_budget, size, d + 1 in rainy) else dropped.append)(cand)
        stops = scheduler.schedule_day(scheduler.order_nearest(day_ids), notes)
        _, _, km = scheduler.day_stats(stops)
        remaining -= sum(scheduler.stop_cost(s["id"], size) for s in stops) + km * scheduler.TRANSPORT_DZD_PER_KM
        days.append({"day": d + 1, "stops": stops})
    return {"days": days}, dropped


def select_plan(prefs, ranked, facts, start_date, errors=None, previous=None, generate=None):
    """LLM chooses places (constrained to 'Day n: i, j'), the deterministic scheduler times them.

    `generate(prompt) -> text` can be injected for tests; by default it is the constrained Qwen generator.
    Returns (plan or None when the LLM chose nothing usable, trace, tool_log).
    """
    trace, log = [], []
    rainy = weather_days(prefs, start_date, log, trace)
    user = select_prompt(prefs, ranked, facts, start_date, rainy, errors)
    if generate is None:
        prompt = llm.chat_prompt([{"role": "system", "content": SELECT_SYSTEM}, {"role": "user", "content": user}])
        generate = lambda p: llm.generate_constrained(p + "Day 1:", SELECT_CHARS, max_new_tokens=24 * prefs["days"])
        answer = "Day 1:" + generate(prompt)
    else:
        answer = generate(user)
    trace.append(f"LLM selection:\n{answer.strip()}")
    chosen = parse_selection(answer, ranked, prefs["days"])
    if not any(chosen):
        return None, trace + ["no valid candidate numbers in the answer"], log
    notes = {i: v[0] for i, v in (facts or {}).items() if v}
    result, dropped = enforce(prefs, chosen, rainy, notes)
    if dropped:
        trace.append(f"Scheduler dropped {dropped} (time, area, budget or rain rules).")
    return result, trace, log


def plan(prefs, ranked, facts, start_date, errors=None, previous=None):
    """Plan with the LLM if available; fall back to the scripted planner. Returns (plan, trace, log, mode)."""
    if llm.available():
        if PLANNER_MODE == "select":
            result, trace, log = select_plan(prefs, ranked, facts, start_date, errors, previous)
            mode = "llm_select"
        else:
            result, trace, log = react_plan(prefs, ranked, facts, start_date, errors, previous)
            mode = "llm_react"
        if result is not None:
            return result, trace, log, mode
        fb, trace2, log2 = scripted_plan(prefs, ranked, facts, start_date)
        return fb, trace + ["LLM produced no valid plan -> fallback"] + trace2, log + log2, "fallback"
    exclude = _problem_ids(errors) if errors else ()
    result, trace, log = scripted_plan(prefs, ranked, facts, start_date, exclude)
    return result, trace, log, "scripted"


def _problem_ids(errors):
    """Ids mentioned in validator errors (the scripted re-planner avoids them)."""
    return {i for e in errors for i in re.findall(r"\((\w+)\)", e) if i in catalog()}
