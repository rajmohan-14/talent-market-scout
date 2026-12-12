"""intake node: interpret the request (plus any clarification answers).

intake is a pure function of (request, answers so far). It runs at the start and
again after every clarification round, so answers are interpreted by exactly the
same logic as the original request, and a vague answer is detected the same way
a vague request is.

Milestone 2 uses simple deterministic rules. Milestone 3 replaces the parsing
with an LLM producing structured output; the node's contract stays the same.
"""

from __future__ import annotations

import re

from scout.config import Settings
from scout.state import Ambiguity, QAPair, ScoutState

GENERIC_ROLES = {
    "engineer", "developer", "analyst", "manager", "consultant",
    "designer", "specialist", "associate", "executive", "technician",
}
VAGUE_ANSWERS = {
    "", "?", "idk", "i don't know", "dont know", "don't know", "not sure",
    "no idea", "any", "anything", "whatever", "n/a", "na", "none", "skip",
}
STATEWIDE_ANSWERS = {"whole state", "entire state", "statewide", "state-wide", "all of it", "everywhere"}

# Minimal lookup tables for the rule-based stub (replaced by the LLM in M3).
US_STATES = {
    "texas", "california", "florida", "new york state", "washington state",
    "illinois", "georgia", "ohio", "pennsylvania", "north carolina",
    "massachusetts", "colorado", "arizona", "virginia", "michigan",
}
CITY_COUNTRY = {
    "bangalore": "in", "bengaluru": "in", "mumbai": "in", "delhi": "in",
    "new delhi": "in", "hyderabad": "in", "chennai": "in", "pune": "in",
    "gurgaon": "in", "noida": "in", "kolkata": "in",
    "london": "gb", "manchester": "gb",
    "new york": "us", "austin": "us", "dallas": "us", "houston": "us",
    "san antonio": "us", "san francisco": "us", "seattle": "us", "chicago": "us",
}
COUNTRY_NAMES = {
    "india": "in", "united states": "us", "usa": "us", "us": "us",
    "united kingdom": "gb", "uk": "gb", "england": "gb",
}


def is_vague(answer: str | None) -> bool:
    return (answer or "").strip().lower().rstrip(".!") in VAGUE_ANSWERS


def parse_request(request: str) -> tuple[str | None, str | None]:
    """Split 'Role, Location' or 'Role in Location'."""
    text = request.strip()
    if "," in text:
        role, location = (p.strip() for p in text.split(",", 1))
    elif re.search(r"\s+in\s+", text, re.I):
        role, location = (p.strip() for p in re.split(r"\s+in\s+", text, maxsplit=1, flags=re.I))
    else:
        role, location = text, ""
    return role or None, location or None


def infer_country(location: str | None) -> str | None:
    if not location:
        return None
    loc = location.lower()
    if loc in US_STATES or any(loc.endswith(", " + s) for s in US_STATES):
        return "us"
    for name, code in {**CITY_COUNTRY, **COUNTRY_NAMES}.items():
        if loc == name or loc.startswith(name + ",") or loc.endswith(", " + name):
            return code
    return None


def _latest_answers(qa: list[QAPair]) -> dict[str, str]:
    latest: dict[str, str] = {}
    for pair in qa:  # later rounds override earlier ones
        latest[pair["field"]] = pair["answer"]
    return latest


def intake(state: ScoutState, settings: Settings) -> dict:
    role, location = parse_request(state["request"])
    answers = _latest_answers(state.get("clarification_answers", []))
    statewide_confirmed = False
    country = None

    if not is_vague(answers.get("role")):
        role = answers["role"].strip()
    if not is_vague(answers.get("location")):
        ans = answers["location"].strip()
        if ans.lower() in STATEWIDE_ANSWERS:
            statewide_confirmed = True
        else:
            location = ans
    if not is_vague(answers.get("country")):
        country = COUNTRY_NAMES.get(answers["country"].strip().lower())

    country = country or infer_country(location)

    ambiguities: list[Ambiguity] = []
    if not role:
        ambiguities.append({"field": "role", "reason": "missing"})
    elif role.lower() in GENERIC_ROLES:
        ambiguities.append({"field": "role", "reason": "generic"})
    if not location:
        ambiguities.append({"field": "location", "reason": "missing"})
    elif location.lower() in US_STATES and not statewide_confirmed:
        ambiguities.append({"field": "location", "reason": "state_or_city"})
    elif country is None:
        ambiguities.append({"field": "country", "reason": "unknown_country"})

    update: dict = {"role": role, "location": location, "country": country}
    rounds = state.get("clarification_rounds", 0)

    # Out of clarification rounds: stop asking, apply defaults, and say so.
    if ambiguities and rounds >= settings.clarify.max_rounds:
        assumptions = []
        for amb in ambiguities:
            if amb["field"] == "role":
                if not role:
                    update["role"] = state["request"].strip()
                    assumptions.append(f"Role unclear after clarification; searched the request text '{update['role']}' as the job title.")
                else:
                    assumptions.append(f"Role '{role}' left generic after clarification; results may span several disciplines.")
            elif amb["field"] == "location":
                if not location:
                    update["location"] = ""
                    assumptions.append("Location not provided; searched country-wide.")
                else:
                    assumptions.append(f"'{location}' treated as the whole state, not one city.")
            elif amb["field"] == "country":
                update["country"] = settings.default_country
                assumptions.append(f"Country for '{location}' unknown; assumed '{settings.default_country}'.")
        if update.get("country") is None:
            update["country"] = settings.default_country
        update["assumptions"] = assumptions
        ambiguities = []

    update["ambiguities"] = ambiguities
    return update
