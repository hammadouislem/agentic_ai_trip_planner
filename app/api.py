"""HTTP API for the React front end: plan a trip, re-plan after an event, and serve the built web app.

Run locally:   uvicorn app.api:app --port 8501        (LLM_BACKEND=rule for an offline run without a GPU)
The React build in web/dist is served at "/" when it exists, so one port (and one Colab tunnel) is enough.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent.extractor import find_city
from agent.graph import run_agent
from agent.replan import replan
from agent.tools import catalog
from agent.validator import plan_cost, unverified, validate
from config import LLM_BACKEND, PLANNER_MODE

WEB_DIST = Path(__file__).resolve().parents[1] / "web" / "dist"

app = FastAPI(title="Algeria trip planner API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])


class PlanRequest(BaseModel):
    """A free-text request plus the ablation switches of the demo."""
    query: str = Field(min_length=3, max_length=1000)
    start_date: dt.date | None = None
    use_recommender: bool = True
    use_rag: bool = True
    use_validator: bool = True


class ReplanRequest(BaseModel):
    """The current plan and preferences (as returned by /api/plan) and an event in plain words."""
    plan: dict[str, Any]
    prefs: dict[str, Any]
    event: str = Field(min_length=3, max_length=200)


def _place(pid: str) -> dict[str, Any]:
    """Public fields of one catalogue entry (coordinates as floats, missing values as None)."""
    p = catalog().get(pid, {})
    num = lambda v: float(v) if v not in (None, "", "None") else None
    return {"id": pid, "name": p.get("name", pid), "city": p.get("city"), "category": p.get("category"),
            "lat": num(p.get("lat")), "lon": num(p.get("lon")), "opening_hours": p.get("opening_hours"),
            "price_dzd": p.get("price_dzd"), "indoor": bool(p.get("indoor")), "rating": p.get("rating"),
            "visit_duration_h": p.get("visit_duration_h")}


def _days(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Plan days with every stop enriched by its catalogue entry (unknown ids are dropped)."""
    return [{"day": d["day"], "date": d.get("date"),
             "stops": [{**_place(s["id"]), "start": s.get("start"), "note": s.get("note", "")}
                       for s in d["stops"] if s.get("id") in catalog()]}
            for d in plan["days"]]


def _unverified(plan: dict[str, Any]) -> dict[str, list[str]]:
    """Names of the stops whose price or opening hours no open source provides."""
    u = unverified(plan)
    return {k: [catalog()[i]["name"] for i in ids if i in catalog()] for k, ids in u.items()}


def covered_cities() -> list[str]:
    """Cities that have at least one place in the catalogue, most places first."""
    counts: dict[str, int] = {}
    for p in catalog().values():
        counts[p["city"]] = counts.get(p["city"], 0) + 1
    return sorted(counts, key=lambda c: (-counts[c], c))


def _notices(query: str, prefs: dict[str, Any], plan: dict[str, Any]) -> list[str]:
    """Plain-language warnings about the request: no recognised city, or a destination with few places."""
    out = []
    if find_city(query) is None:
        out.append(f"No wilaya was recognised in your request, so this plan is for {prefs['destination']}. "
                   "Name the city (e.g. Béjaïa, Annaba, Biskra) to plan somewhere else.")
    n = sum(p["city"] == prefs["destination"] for p in catalog().values())
    if n < 4:
        out.append(f"The catalogue lists only {n} place(s) in {prefs['destination']}, so places within 80 km "
                   "are added and some days may be short.")
    empty = [d["day"] for d in plan["days"] if not d["stops"]]
    if empty:
        out.append(f"Day(s) {', '.join(map(str, empty))} are left free: no place nearby fits the time, budget and "
                   "weather rules (on a rainy day only indoor places are allowed).")
    return out


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Backend configuration, shown in the UI footer."""
    return {"ok": True, "llm_backend": LLM_BACKEND, "planner_mode": PLANNER_MODE, "cities": covered_cities()}


@app.post("/api/plan")
def plan_trip(req: PlanRequest) -> dict[str, Any]:
    """Run the agent once. Sync on purpose: FastAPI runs it in a worker thread, the model call blocks."""
    start = (req.start_date or dt.date.today() + dt.timedelta(days=2)).isoformat()
    try:
        res = run_agent(req.query, start, use_recommender=req.use_recommender, use_rag=req.use_rag,
                        use_validator=req.use_validator)
    except Exception as e:  # surface agent failures as a readable 500 instead of a stack trace
        raise HTTPException(status_code=500, detail=f"Agent failed: {type(e).__name__}: {e}") from e
    prefs = res["prefs"]
    return {
        "prefs": prefs, "plan": res["plan"], "days": _days(res["plan"]), "notices": _notices(req.query, prefs, res["plan"]),
        "errors": validate(res["plan"], prefs), "unverified": _unverified(res["plan"]),
        "metrics": {"cost_dzd": res["cost_dzd"], "budget_dzd": prefs.get("budget_dzd"),
                    "loops": res.get("loops", 0), "latency_s": res["latency_s"]},
        "sources": {"extractor": res.get("extract_source"), "ranking": res.get("rank_method"),
                    "planner": res.get("plan_mode")},
        "ranked": [{"id": i, "name": catalog()[i]["name"], "category": catalog()[i].get("category"),
                    "score": round(float(s), 4)} for i, s in res.get("ranked", []) if i in catalog()],
        "facts": {catalog()[pid]["name"]: passages for pid, passages in res.get("facts", {}).items()
                  if pid in catalog()},
        "trace": res.get("trace", []), "tool_log": res.get("tool_log", []),
    }


@app.post("/api/replan")
def replan_trip(req: ReplanRequest) -> dict[str, Any]:
    """Apply one event ('rain on day 2', 'Timgad closed', 'budget cut to 15000') to an existing plan."""
    try:
        new_plan, changes, ev = replan(req.plan, req.event, req.prefs)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not apply the event: {e}") from e
    prefs = {**req.prefs, "budget_dzd": ev["budget"]} if ev.get("type") == "budget" and ev.get("budget") else req.prefs
    return {"plan": new_plan, "days": _days(new_plan), "changes": changes, "event": ev,
            "errors": validate(new_plan, prefs), "cost_dzd": plan_cost(new_plan, prefs["group"])}


if WEB_DIST.exists():  # production: the built React app on the same port as the API
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
