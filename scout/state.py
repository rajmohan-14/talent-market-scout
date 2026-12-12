"""Typed graph state shared by every node.

Each node receives the full state and returns a dict containing ONLY the fields
it changed. LangGraph merges that partial update into the state:

* plain fields are overwritten by the new value;
* fields annotated with a reducer (``Annotated[list, operator.add]``) are
  appended to, so history (assumptions, search log) accumulates across steps.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

AmbiguousField = Literal["role", "location", "country"]


class Ambiguity(TypedDict):
    field: AmbiguousField  # which part of the request is unclear
    reason: str  # why it is unclear (used to word the question)


class Question(TypedDict):
    field: AmbiguousField  # answer will be applied to this field
    question: str


class QAPair(TypedDict):
    round: int
    field: AmbiguousField
    question: str
    answer: str


class SearchPlan(TypedDict):
    titles: list[str]  # job-title variants to query
    location: str
    country: str  # Adzuna country code, e.g. "in", "us"
    max_days_old: int  # only postings newer than this
    target_postings: int
    strategy: str  # human-readable description of how this plan was built


class SearchLogEntry(TypedDict):
    attempt: int  # 1 = initial search, 2-3 = broadened retries
    strategy: str
    titles: list[str]
    location: str
    max_days_old: int
    fetched: int  # postings returned by the API in this attempt
    duplicates_removed: int  # already seen (this attempt or earlier)
    new_unique: int
    total_unique: int  # cumulative unique postings after this attempt
    errors: list[str]


class ScoutState(TypedDict, total=False):
    # --- Intake: what the user asked for -----------------------------------
    request: str  # original free-text request, never modified
    role: str | None
    location: str | None
    country: str | None  # Adzuna country code
    seniority: str | None
    work_mode: str | None  # remote / hybrid / on-site

    # --- Human-in-the-loop -------------------------------------------------
    ambiguities: list[Ambiguity]  # what is still unclear; drives routing
    clarifying_questions: list[Question]  # questions for the current round
    clarification_answers: Annotated[list[QAPair], operator.add]  # Q&A history, appended
    clarification_rounds: int  # pauses so far; caps the loop
    assumptions: Annotated[list[str], operator.add]  # appended, never overwritten

    # --- Search --------------------------------------------------------------
    search_plan: SearchPlan
    broaden_count: int  # retries used (max 2)
    search_log: Annotated[list[SearchLogEntry], operator.add]  # one entry per fetch
    postings: list[dict[str, Any]]  # cumulative unique postings

    # --- Outputs -------------------------------------------------------------
    analysis: dict[str, Any]
    brief: dict[str, Any]
