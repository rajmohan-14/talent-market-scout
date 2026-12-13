"""intake node: understand the request, then decide (in Python) what is unclear.

Flow on every run of this node:
1. LLM extraction - ONCE per graph run. The structured result is stored in
   state["request_extraction"]; later passes (after clarification answers)
   reuse it, so resuming a paused run never repeats the LLM call.
2. Deterministic checks on the model's output (scout/intake_validation.py).
   Anything not grounded in the request, or invalid, is ignored and noted.
3. Merge with precedence: clarification answer > validated model value >
   rule-based parse of the request.
4. Python alone decides the ambiguities (and therefore the questions):
   missing or generic role, missing location, state-vs-city, unknown or
   unsupported country, remote/on-site conflict. The model cannot suppress
   these checks, and cannot add questions of its own.
5. When clarification rounds run out, defaults are applied and recorded
   as assumptions. Nothing is silently invented.

Without a model (or if it fails), steps 2-5 run on the rule-based parse alone.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from scout.config import Settings
from scout.deps import Dependencies
from scout.intake_validation import (
    adzuna_supported,
    currency_in_text,
    grounded,
    normalize_country,
    seniority_in_text,
    validate_currency,
    work_mode_conflict,
    work_modes_in_text,
)
from scout.memory import active_store, current_user, load_preferences, save_preferences
from scout.models.intake import INTAKE_SYSTEM_PROMPT, IntakeExtraction
from scout.state import Ambiguity, QAPair, ScoutState

GENERIC_ROLES = {
    "engineer", "developer", "analyst", "manager", "consultant", "designer", "specialist", "associate",
    "executive", "technician", "job", "jobs", "role", "roles", "position", "positions", "vacancy",
    "vacancies", "someone", "people", "staff", "hire", "hiring",
}
VAGUE_ANSWERS = {
    "", "?", "idk", "i don't know", "dont know", "don't know", "not sure", "no idea", "any", "anything",
    "whatever", "n/a", "na", "none", "skip",
}
STATEWIDE_ANSWERS = {"whole state", "entire state", "statewide", "state-wide", "all of it", "everywhere"}
_STATEWIDE = re.compile(r"^(?:the\s+)?(?:whole|entire|all(?:\s+of)?)(?:\s+the)?\s+(?:state\b|of\s+\w+)|statewide|state-wide",
                        re.IGNORECASE)


def is_statewide(answer: str, location: str | None) -> bool:
    """'whole state', 'Whole state of Texas', 'all of Texas', 'the entire state' -> True."""
    a = answer.strip().lower().rstrip(".!")
    if a in STATEWIDE_ANSWERS or _STATEWIDE.search(a):
        return location is None or location.lower() in a or "state" in a
    return False

# Minimal lookup tables for the rule-based path.
US_STATES = {
    "texas", "california", "florida", "new york state", "washington state", "illinois", "georgia", "ohio",
    "pennsylvania", "north carolina", "massachusetts", "colorado", "arizona", "virginia", "michigan",
}
CITY_COUNTRY = {
    "bangalore": "in", "bengaluru": "in", "mumbai": "in", "delhi": "in", "new delhi": "in", "hyderabad": "in",
    "chennai": "in", "pune": "in", "gurgaon": "in", "gurugram": "in", "noida": "in", "kolkata": "in",
    "london": "gb", "manchester": "gb", "new york": "us", "austin": "us", "dallas": "us", "houston": "us",
    "san antonio": "us", "san francisco": "us", "seattle": "us", "chicago": "us",
}
COUNTRY_NAMES = {
    "india": "in", "united states": "us", "usa": "us", "us": "us", "united kingdom": "gb", "uk": "gb",
    "england": "gb",
}


def is_vague(answer: str | None) -> bool:
    return (answer or "").strip().lower().rstrip(".!") in VAGUE_ANSWERS


def parse_request(request: str) -> tuple[str | None, str | None]:
    """Rule-based split of 'Role, Location' or 'Role in Location'.

    Optional details after ' | ' (e.g. 'Data Analyst, Bangalore | Work mode: remote | Currency: INR',
    as the web form sends them) are not part of the role or location. They are still read from the
    full request by the seniority, work-mode and currency checks.
    """
    text = request.split(" | ", 1)[0].strip()
    if "," in text:
        role, location = (p.strip() for p in text.split(",", 1))
    elif re.search(r"\s+in\s+", text, re.I):
        role, location = (p.strip() for p in re.split(r"\s+in\s+", text, maxsplit=1, flags=re.I))
    else:
        role, location = text, ""
    return role or None, location or None


def infer_country(location: str | None) -> str | None:
    """Country from the lookup tables only (None if unknown)."""
    if not location:
        return None
    loc = location.lower().strip()
    if loc in US_STATES or any(loc.endswith(", " + s) for s in US_STATES):
        return "us"
    for name, code in {**CITY_COUNTRY, **COUNTRY_NAMES}.items():
        if loc == name or loc.startswith(name + ",") or loc.endswith(", " + name):
            return code
    return None


def _country_stated(text: str) -> str | None:
    for name, code in COUNTRY_NAMES.items():
        if re.search(rf"\b{re.escape(name)}\b", text, re.I) and name not in ("us",):
            return code
    return None


def extract_with_llm(llm: Any, request: str) -> dict:
    """Call the model once. Always returns a dict describing what happened."""
    if llm is None:
        return {"status": "skipped", "reason": "no intake model configured", "data": None}
    try:
        structured = llm.with_structured_output(IntakeExtraction, method="json_schema")
        out = structured.invoke([SystemMessage(INTAKE_SYSTEM_PROMPT), HumanMessage(request)])
        if not isinstance(out, IntakeExtraction):
            out = IntakeExtraction.model_validate(out)
        return {"status": "ok", "reason": None, "data": out.model_dump()}
    except Exception as e:  # timeout, unavailable service, malformed / schema-violating output
        return {"status": "failed", "reason": type(e).__name__, "data": None}


def _latest_answers(qa: list[QAPair]) -> dict[str, str]:
    latest: dict[str, str] = {}
    for pair in qa:
        latest[pair["field"]] = pair["answer"]
    return latest


def interpret(request: str, extraction: dict, answers: dict[str, str]) -> tuple[dict, list[str], bool]:
    """Merge model output, rules and answers. Returns (fields, notes, statewide_confirmed)."""
    notes: list[str] = []
    rule_role, rule_location = parse_request(request)
    data = extraction.get("data") or {}
    if extraction["status"] == "ok":
        notes.append("Request interpreted with structured output from the intake model; every field checked in Python.")
    elif extraction["status"] == "failed":
        notes.append(f"Intake model unavailable ({extraction['reason']}); rule-based parsing used instead.")

    # role / location: the model's value is used only if grounded in the request text
    role, location = rule_role, rule_location
    for key in ("role", "location"):
        proposed = data.get(key)
        if proposed and grounded(proposed, request):
            if key == "role":
                role = proposed.strip()
            else:
                location = proposed.strip()
        elif proposed:
            notes.append(f"Model proposed {key} '{proposed}', which is not stated in the request; ignored.")
        elif extraction["status"] == "ok":
            # The model says the request does not state this field. Trust that over the rule-based
            # split ("Looking to hire in Bangalore" -> role "Looking to hire"): asking one question is
            # cheaper than searching for the wrong job.
            if key == "role":
                role = None
            else:
                location = None

    seniority = seniority_in_text(request)  # decided from the request text
    if data.get("seniority") and data["seniority"] != seniority:
        notes.append(f"Model suggested seniority '{data['seniority']}', not supported by the request text; ignored.")
    currency, problem = validate_currency(data.get("currency"), request)
    if problem:
        notes.append(f"Model {problem}; ignored.")
    if currency is None and len(currency_in_text(request)) == 1:
        currency = currency_in_text(request)[0]

    modes = work_modes_in_text(request)
    work_mode = data.get("work_mode") if data.get("work_mode") in modes else (next(iter(modes)) if len(modes) == 1 else None)
    conflict = work_mode_conflict(request)

    statewide = False
    if not is_vague(answers.get("role")):
        role = answers["role"].strip()
    if not is_vague(answers.get("location")):
        ans = answers["location"].strip()
        if is_statewide(ans, location):
            statewide = True
        else:
            location = ans
    if answers.get("work_mode"):
        chosen = work_modes_in_text(answers["work_mode"])
        if len(chosen) == 1:
            work_mode, conflict = chosen.pop(), False

    # country: answer > stated in request > lookup table > validated model inference
    country = None
    if not is_vague(answers.get("country")):
        country = COUNTRY_NAMES.get(answers["country"].strip().lower()) or normalize_country(answers["country"])[0]
    table = infer_country(location)
    model_country, bad = normalize_country(data.get("country_code"))
    if bad:
        notes.append(f"Model returned {bad}; ignored.")
    stated = _country_stated(request)
    if country is None:
        country = stated or table
        if country is None and model_country:
            country = model_country
            notes.append(f"Country '{model_country}' inferred by the intake model from '{location}' (not stated in the request).")
        elif country and not stated and location:
            notes.append(f"Country '{country}' inferred from location '{location}' (not stated in the request).")
        if model_country and country and model_country != country:
            notes.append(f"Model suggested country '{model_country}', which conflicts with '{country}'; kept '{country}'.")

    fields = {"role": role, "location": location, "country": country, "seniority": seniority,
              "work_mode": work_mode, "currency": currency, "work_mode_conflict": conflict}
    if seniority:
        notes.append(f"Seniority '{seniority}' taken from the request.")
    if work_mode and not conflict:
        notes.append(f"Work mode '{work_mode}' recorded; the Adzuna search does not filter by work mode.")
    if currency:
        notes.append(f"Requested currency {currency}; salaries are reported in the currency each employer "
                     "advertised and are never converted.")
    return fields, notes, statewide


def find_ambiguities(f: dict, statewide: bool) -> list[Ambiguity]:
    """Python decides what to ask. The model cannot add or remove items."""
    out: list[Ambiguity] = []
    role, location, country = f["role"], f["location"], f["country"]
    if not role:
        out.append({"field": "role", "reason": "missing"})
    elif role.lower() in GENERIC_ROLES:
        out.append({"field": "role", "reason": "generic"})
    if not location:
        out.append({"field": "location", "reason": "missing"})
    elif location.lower() in US_STATES and not statewide:
        out.append({"field": "location", "reason": "state_or_city"})
    elif country is None:
        out.append({"field": "country", "reason": "unknown_country"})
    elif not adzuna_supported(country):
        out.append({"field": "country", "reason": "unsupported_country"})
    if f["work_mode_conflict"]:
        out.append({"field": "work_mode", "reason": "conflict"})
    return out


def intake(state: ScoutState, deps: Dependencies) -> dict:
    settings: Settings = deps.settings
    update: dict[str, Any] = {}
    extraction = state.get("request_extraction")
    if extraction is None:  # first pass only: never repeated after a resume
        extraction = extract_with_llm(deps.intake_llm, state["request"])
        update["request_extraction"] = extraction

    answers = _latest_answers(state.get("clarification_answers", []))
    fields, notes, statewide = interpret(state["request"], extraction, answers)
    ambiguities = find_ambiguities(fields, statewide)

    rounds = state.get("clarification_rounds", 0)
    if ambiguities and rounds >= settings.clarify.max_rounds:  # stop asking; state the defaults
        assumptions = []
        for amb in ambiguities:
            field, role, location = amb["field"], fields["role"], fields["location"]
            if field == "role":
                if not role:
                    fields["role"] = state["request"].strip()
                    assumptions.append(f"Role unclear after clarification; searched the request text '{fields['role']}' as the job title.")
                else:
                    assumptions.append(f"Role '{role}' left generic after clarification; results may span several disciplines.")
            elif field == "location":
                if not location:
                    fields["location"] = ""
                    assumptions.append("Location not provided; searched country-wide.")
                else:
                    assumptions.append(f"'{location}' treated as the whole state, not one city.")
            elif field == "country":
                fields["country"] = settings.default_country
                assumptions.append(f"Country for '{location}' could not be resolved to one Adzuna covers; "
                                   f"assumed '{settings.default_country}'.")
            elif field == "work_mode":
                fields["work_mode_conflict"] = False
                assumptions.append("Work mode left unspecified after clarification; postings of all work modes are included.")
        if fields["country"] is None:
            fields["country"] = settings.default_country
        update["assumptions"] = assumptions
        ambiguities = []

    notes += apply_memory(fields, state["request"])

    update.update({k: fields[k] for k in ("role", "location", "country", "seniority", "work_mode", "currency")})
    update["intake_notes"] = notes
    update["ambiguities"] = ambiguities
    return update


def apply_memory(fields: dict, request: str) -> list[str]:
    """Long-term memory (LangGraph Store): save what the user stated, fill what they left out.

    Only values the user stated (validated from the request text or a clarifying answer) are saved.
    A stated value always wins; a remembered one is used only when nothing was stated, and is
    disclosed. Without a store (memory off) this does nothing.
    """
    store = active_store()
    if store is None:
        return []
    user = current_user()
    stated = {"currency": fields.get("currency"),
              "work_mode": None if fields.get("work_mode_conflict") else fields.get("work_mode")}
    remembered = load_preferences(store, user)
    notes = []
    for key, label in (("currency", "Currency"), ("work_mode", "Work mode")):
        pref = remembered.get(key)
        if stated[key] or not pref or (key == "work_mode" and fields.get("work_mode_conflict")):
            continue
        fields[key] = pref["value"]
        notes.append(f"{label} '{pref['value']}' applied from your saved preferences (remembered from the request "
                     f"'{pref['from_request']}' on {pref['saved_at'][:10]}); state a {label.lower()} in the request "
                     "to override it.")
    saved = save_preferences(store, user, stated, request)
    if saved:
        notes.append("Saved for later runs: " + ", ".join(f"{k.replace('_', ' ')} '{stated[k]}'" for k in saved) + ".")
    return notes
