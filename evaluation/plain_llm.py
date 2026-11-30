"""Baseline: plain LLM writes the itinerary in one shot (no recommender, RAG, tools or validator)."""
import time

from agent import llm
from agent.planner import finalize
from agent.recommender import candidates
from agent.tools import catalog
from evaluation.metrics import parse_json

SYSTEM = ("You are a travel planner for Algeria. Answer only with JSON: "
          '{"days": [{"day": 1, "stops": [{"id": "<place id>", "start": "HH:MM", "note": "tip"}]}]}')


def naive_plan(prefs):
    """Offline stand-in for the LLM: first places of the city at fixed times, no checks at all."""
    ids = candidates(prefs["destination"])
    times = ["09:00", "11:00", "14:00", "16:00"]
    return {"days": [{"day": d + 1, "stops": [{"id": i, "start": t, "note": ""}
                                               for i, t in zip(ids[d * 3:(d + 1) * 3], times)]}
                     for d in range(prefs["days"])]}


def plain_plan(query, prefs):
    """Return (plan, latency_s, mode) for the no-tools baseline."""
    t0 = time.perf_counter()
    if not llm.available():
        return naive_plan(prefs), round(time.perf_counter() - t0, 2), "naive_offline"
    names = ", ".join(f"{i} ({catalog()[i]['name']})" for i in candidates(prefs["destination"]))
    user = f"Request: {query}\nTrip length: {prefs['days']} days.\nPlaces you may use: {names}"
    plan = parse_json(llm.chat(SYSTEM, user, use_adapter=False, max_new_tokens=900)) or {"days": []}
    return finalize(plan, prefs, None), round(time.perf_counter() - t0, 2), "plain_llm"
