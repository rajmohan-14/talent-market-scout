"""Second human-in-the-loop pause: the user approves or edits the search plan before fetching.

Only used when the run was started with review_plan=True (CLI --review-plan, dashboard checkbox).
The node pauses with interrupt(); Command(resume=...) returns the user's decision:

    "approve" / {"action": "approve"}                          -> fetch with the plan as drafted
    {"action": "edit", "title": "...", "location": "..."}      -> rebuild the plan from the edits

Edits go through the same build_plan() rules as the original plan (title variants, then the whole
country; never more than the allowed retries; the 30-day window cannot be changed). The country
stays the one decided at intake. Every decision is recorded in state and shown in the run notes.
"""

from __future__ import annotations

import re

from langgraph.types import interrupt

from scout.config import Settings
from scout.nodes.brief import plan_summary
from scout.nodes.search import build_plan
from scout.state import PlanReview, ScoutState

PLAN_REVIEW_KIND = "plan_review"
WHOLE_COUNTRY_WORDS = {"", "-", "whole country", "entire country", "all", "anywhere", "nationwide"}
_BAD_CHARS = re.compile(r"[|<>{}\[\]\\]")


class PlanEditError(ValueError):
    """An edit that cannot be applied (the caller should ask again)."""


def parse_plan_reply(reply, current_title: str, current_location: str) -> dict:
    """Normalise a resume value into {"action": "approve"} or {"action": "edit", "title", "location"}.

    Raises PlanEditError for an edit that is not usable, so callers can validate before resuming.
    """
    if reply is None or (isinstance(reply, str) and reply.strip().lower() in {"", "y", "yes", "approve", "ok"}):
        return {"action": "approve"}
    if isinstance(reply, str):
        raise PlanEditError("Reply 'approve', or send an edit with a title and/or location.")
    if not isinstance(reply, dict):
        raise PlanEditError("Unrecognised reply to the plan review.")
    action = str(reply.get("action", "approve")).strip().lower()
    if action == "approve":
        return {"action": "approve"}
    if action != "edit":
        raise PlanEditError(f"Unknown action '{action}'; use 'approve' or 'edit'.")

    title = " ".join(str(reply.get("title") or current_title).split())
    raw_location = reply.get("location")
    location = current_location if raw_location is None else " ".join(str(raw_location).split())
    if location.lower() in WHOLE_COUNTRY_WORDS:
        location = ""
    if not 2 <= len(title) <= 80:
        raise PlanEditError("The title must be 2-80 characters.")
    if len(location) > 80:
        raise PlanEditError("The location must be at most 80 characters.")
    if _BAD_CHARS.search(title) or _BAD_CHARS.search(location) or "," in title:
        raise PlanEditError("Use a plain job title (no commas or | < > { } [ ] \\) and a plain location.")
    if title == current_title and location == current_location:
        return {"action": "approve"}  # nothing actually changed
    return {"action": "edit", "title": title, "location": location}


def review_payload(state: ScoutState) -> dict:
    plan = state["search_plan"]
    return {
        "kind": PLAN_REVIEW_KIND,
        "question": "Approve this search plan, or edit the title or location before fetching?",
        "editable": ["title", "location"],
        "country": plan["country"],
        "current": {"title": plan["titles"][0], "location": plan["location"]},
        "plan": plan_summary(plan),
        "note": "The country, the 30-day window and the retry limit stay as they are.",
    }


def approve_plan(state: ScoutState, settings: Settings) -> dict:
    plan = state["search_plan"]
    title, location = plan["titles"][0], plan["location"]
    reply = interrupt(review_payload(state))
    try:
        decision = parse_plan_reply(reply, title, location)
    except PlanEditError as e:  # defensive: the CLI and API validate before resuming
        review: PlanReview = {"decision": "approved", "note": f"edit ignored ({e}); plan used as drafted",
                              "title_before": title, "title_after": title,
                              "location_before": location, "location_after": location}
        return {"plan_reviews": [review]}

    if decision["action"] == "approve":
        review = {"decision": "approved", "note": "plan approved as drafted",
                  "title_before": title, "title_after": title,
                  "location_before": location, "location_after": location}
        return {"plan_reviews": [review]}

    new_plan = build_plan(decision["title"], decision["location"], plan["country"], settings)
    new_plan["strategy"] = "initial: plan as edited by the user, last 30 days"
    changes = []
    if decision["title"] != title:
        changes.append(f"title '{title}' → '{decision['title']}'")
    if decision["location"] != location:
        changes.append(f"location '{location or 'whole country'}' → '{decision['location'] or 'whole country'}'")
    review = {"decision": "edited", "note": "plan edited by the user: " + "; ".join(changes),
              "title_before": title, "title_after": decision["title"],
              "location_before": location, "location_after": decision["location"]}
    # The edited title becomes the role the analysis checks relevance against, so postings for the
    # title the user asked for are not excluded as unrelated to the original wording.
    return {"search_plan": new_plan, "broaden_count": 0, "plan_reviews": [review],
            "role": decision["title"], "location": decision["location"], "seniority": None}
