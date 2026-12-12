"""analyse and write_brief: placeholders in Milestone 2.

They exist now so the graph is complete end to end. Milestone 7 implements the
real batched analysis; Milestone 8 replaces the brief with Pydantic output.
"""

from __future__ import annotations

from scout.config import Settings
from scout.state import ScoutState


def analyse(state: ScoutState, settings: Settings) -> dict:
    n = len(state.get("postings", []))
    target = settings.search.min_relevant_postings
    return {
        "analysis": {
            "posting_count": n,
            "target_postings": target,
            "fetch_attempts": len(state.get("search_log", [])),
            "insufficient_data": n < target,
        }
    }


def write_brief(state: ScoutState) -> dict:
    analysis = state["analysis"]
    return {
        "brief": {
            "status": "placeholder (structured brief arrives in Milestone 8)",
            "role": state.get("role"),
            "location": state.get("location"),
            "postings_analysed": analysis["posting_count"],
            "insufficient_data": analysis["insufficient_data"],
            "run_notes": {
                "target_postings": analysis["target_postings"],
                "fetch_attempts": analysis["fetch_attempts"],
                "search_log": state.get("search_log", []),
                "clarification": state.get("clarification_answers", []),
                "assumptions": state.get("assumptions", []),
            },
        }
    }
