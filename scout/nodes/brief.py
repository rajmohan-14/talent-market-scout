"""analyse and write_brief: placeholders in Milestone 2.

They exist now so the graph is complete end to end. Milestone 7 implements the
real batched analysis; Milestone 8 replaces the brief with Pydantic output.
"""

from __future__ import annotations

from scout.config import Settings
from scout.state import ScoutState


def analyse(state: ScoutState, settings: Settings) -> dict:
    n = len(state.get("postings", []))
    return {
        "analysis": {
            "posting_count": n,
            "insufficient_data": n < settings.search.min_relevant_postings,
        }
    }


def write_brief(state: ScoutState) -> dict:
    return {
        "brief": {
            "status": "placeholder (structured brief arrives in Milestone 8)",
            "role": state.get("role"),
            "location": state.get("location"),
            "postings_analysed": state["analysis"]["posting_count"],
            "insufficient_data": state["analysis"]["insufficient_data"],
            "assumptions": state.get("assumptions", []),
        }
    }
