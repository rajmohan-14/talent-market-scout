"""Builds the Talent Market Scout StateGraph.

    START -> intake --(clear?)--> plan_search --(review on?)--> [approve_plan] -> fetch --(enough?)--> prepare_analysis
             --Send x N--> extract_skills (parallel) --> analyse -> write_brief -> END
               ^         | no                    ^         | no, retries left
               |         v                       |         v
           ask_user <- generate_questions        +----- broaden

Routing functions only READ state and return the next node's name; every state
change happens inside a node. That keeps decisions pure and easy to test.
"""

from __future__ import annotations

from functools import partial
from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore

from scout.config import SearchLimits
from scout.deps import Dependencies
from scout.nodes.brief import analyse, write_brief
from scout.nodes.clarify import ask_user, generate_questions
from scout.nodes.intake import intake
from scout.nodes.plan_review import approve_plan
from scout.nodes.search import broaden, fetch, plan_search
from scout.nodes.skills import dispatch_batches, extract_skills, prepare_analysis
from scout.state import ScoutState


# --- Decision 1: is the request clear? -------------------------------------
def route_after_intake(state: ScoutState) -> Literal["generate_questions", "plan_search"]:
    return "generate_questions" if state.get("ambiguities") else "plan_search"


# --- Optional second pause: review the plan before fetching ----------------
def route_after_plan(state: ScoutState) -> Literal["approve_plan", "fetch"]:
    """Pause for plan approval only when the run asked for it, and only once."""
    return "approve_plan" if state.get("review_plan") and not state.get("plan_reviews") else "fetch"


# --- Decision 2: do we have enough postings? -------------------------------
def route_after_fetch(
    state: ScoutState, limits: SearchLimits
) -> Literal["analyse", "broaden"]:
    if len(state.get("postings", [])) >= limits.min_relevant_postings:
        return "analyse"
    if state.get("broaden_count", 0) < limits.max_broaden_retries:
        return "broaden"
    return "analyse"  # retries used up: continue and disclose thin data


def build_graph(deps: Dependencies, checkpointer: BaseCheckpointSaver | None = None,
                store: BaseStore | None = None):
    """store: optional LangGraph Store for long-term memory (preferences across runs, see scout.memory)."""
    s = deps.settings
    g = StateGraph(ScoutState)

    g.add_node("intake", partial(intake, deps=deps))  # LLM extraction (once) + Python validation
    g.add_node("generate_questions", partial(generate_questions, settings=s))
    g.add_node("ask_user", ask_user)
    g.add_node("plan_search", partial(plan_search, settings=s))
    g.add_node("approve_plan", partial(approve_plan, settings=s))  # optional pause: approve/edit plan
    g.add_node("fetch", partial(fetch, deps=deps))  # model-driven search_jobs tool call
    g.add_node("broaden", broaden)
    g.add_node("prepare_analysis", partial(prepare_analysis, deps=deps))  # relevance + batches (default 25)
    g.add_node("extract_skills", partial(extract_skills, deps=deps))  # one run per Send (parallel)
    g.add_node("analyse", partial(analyse, deps=deps))
    g.add_node("write_brief", partial(write_brief, deps=deps))

    g.add_edge(START, "intake")
    g.add_conditional_edges(
        "intake",
        route_after_intake,
        {"generate_questions": "generate_questions", "plan_search": "plan_search"},
    )
    g.add_edge("generate_questions", "ask_user")
    g.add_edge("ask_user", "intake")  # re-interpret the request with the answers
    g.add_conditional_edges("plan_search", route_after_plan, {"approve_plan": "approve_plan", "fetch": "fetch"})
    g.add_edge("approve_plan", "fetch")
    g.add_conditional_edges(
        "fetch",
        partial(route_after_fetch, limits=s.search),
        {"broaden": "broaden", "analyse": "prepare_analysis"},
    )
    g.add_edge("broaden", "fetch")
    # Fan-out: one Send("extract_skills", batch) per batch; fan-in: analyse runs once after all of them.
    g.add_conditional_edges("prepare_analysis", dispatch_batches, ["extract_skills", "analyse"])
    g.add_edge("extract_skills", "analyse")
    g.add_edge("analyse", "write_brief")
    g.add_edge("write_brief", END)

    # The checkpointer saves state after every step, keyed by thread_id,
    # which is what lets an interrupted run resume later.
    # The store is long-term memory shared across threads and runs (user preferences).
    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store)
