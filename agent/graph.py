"""LangGraph workflow: extract -> recommend -> retrieve -> plan -> validate -> (replan, max 2 loops) -> end."""
import datetime as dt
import time
from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, StateGraph

from agent import extractor, planner, rag_kb, recommender
from agent.validator import plan_cost, validate
from config import MAX_REPLAN_LOOPS


class AgentState(TypedDict, total=False):
    """Everything the nodes read and write."""
    query: str
    start_date: str
    use_recommender: bool
    use_rag: bool
    use_validator: bool
    seed: int
    prefs: Dict[str, Any]
    extract_source: str
    ranked: List[Any]
    rank_method: str
    facts: Dict[str, List[str]]
    plan: Dict[str, Any]
    plan_mode: str
    errors: List[str]
    loops: int
    trace: List[str]
    tool_log: List[Dict[str, Any]]
    timings: Dict[str, float]


def _timed(name, fn):
    """Wrap a node so its latency is recorded in state['timings']."""
    def node(state):
        """Run the wrapped node and add its duration to the timings."""
        t0 = time.perf_counter()
        out = fn(state)
        out["timings"] = {**state.get("timings", {}), name: state.get("timings", {}).get(name, 0) + time.perf_counter() - t0}
        return out
    return node


def extract_node(state):
    """Node 1: LoRA LLM turns the free-text request into preferences (skipped if prefs are given)."""
    if state.get("prefs"):
        return {"extract_source": "given"}
    prefs, source = extractor.extract(state["query"])
    return {"prefs": prefs, "extract_source": source}


def recommend_node(state):
    """Node 2: two-tower ranking of nearby attractions (random order when ablated)."""
    if state.get("use_recommender", True):
        ranked, method = recommender.rank(state["prefs"])
    else:
        ranked, method = recommender.unranked(state["prefs"], seed=state.get("seed", 0))
    return {"ranked": ranked, "rank_method": method}


def retrieve_node(state):
    """Node 3: RAG facts for the top places (empty when ablated)."""
    if not state.get("use_rag", True):
        return {"facts": {}}
    return {"facts": rag_kb.facts_for([i for i, _ in state["ranked"][:8]])}


def plan_node(state):
    """Node 4: first draft by the ReAct planner."""
    plan, trace, log, mode = planner.plan(state["prefs"], state["ranked"], state["facts"], state["start_date"])
    return {"plan": plan, "plan_mode": mode, "trace": trace, "tool_log": log, "loops": 0}


def validate_node(state):
    """Node 5: plain-Python checks."""
    return {"errors": validate(state["plan"], state["prefs"])}


def replan_node(state):
    """Node 6: planner fixes the draft using validator feedback."""
    plan, trace, log, mode = planner.plan(state["prefs"], state["ranked"], state["facts"], state["start_date"],
                                          errors=state["errors"], previous=state["plan"])
    return {"plan": plan, "plan_mode": mode, "loops": state["loops"] + 1,
            "trace": state["trace"] + [f"--- replan {state['loops'] + 1}: {state['errors']}"] + trace,
            "tool_log": state["tool_log"] + log}


def after_plan(state):
    """Skip validation entirely in the 'no validator' ablation."""
    return "validate" if state.get("use_validator", True) else END


def after_validate(state):
    """Loop back to replan while errors remain and fewer than MAX_REPLAN_LOOPS were used."""
    return "replan" if state["errors"] and state["loops"] < MAX_REPLAN_LOOPS else END


def build_graph():
    """Assemble and compile the LangGraph state machine."""
    g = StateGraph(AgentState)
    for name, fn in [("extract", extract_node), ("recommend", recommend_node), ("retrieve", retrieve_node),
                     ("plan", plan_node), ("validate", validate_node), ("replan", replan_node)]:
        g.add_node(name, _timed(name, fn))
    g.set_entry_point("extract")
    g.add_edge("extract", "recommend")
    g.add_edge("recommend", "retrieve")
    g.add_edge("retrieve", "plan")
    g.add_conditional_edges("plan", after_plan, {"validate": "validate", END: END})
    g.add_edge("replan", "validate")
    g.add_conditional_edges("validate", after_validate, {"replan": "replan", END: END})
    return g.compile()


APP = build_graph()


def run_agent(query, start_date=None, prefs=None, use_recommender=True, use_rag=True, use_validator=True, seed=0):
    """Run the whole agent on one request and return the final state (+ total latency and cost)."""
    start_date = start_date or (dt.date.today() + dt.timedelta(days=2)).isoformat()
    t0 = time.perf_counter()
    state = APP.invoke({"query": query, "start_date": start_date, "prefs": prefs, "use_recommender": use_recommender,
                        "use_rag": use_rag, "use_validator": use_validator, "seed": seed, "errors": [], "loops": 0})
    state["latency_s"] = round(time.perf_counter() - t0, 2)
    state["cost_dzd"] = plan_cost(state["plan"], state["prefs"]["group"])
    return state
