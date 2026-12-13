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

AmbiguousField = Literal["role", "location", "country", "work_mode"]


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


class PlanStep(TypedDict):
    titles: list[str]  # title query for this step
    location: str  # "" = whole country
    reason: str  # why this step exists, e.g. "broader title (seniority words removed)"


class PlanReview(TypedDict):
    decision: Literal["approved", "edited"]
    note: str  # what the user did, in words
    title_before: str
    title_after: str
    location_before: str  # "" = whole country
    location_after: str


class SearchPlan(TypedDict, total=False):
    titles: list[str]  # title query for the next attempt
    location: str
    country: str  # Adzuna country code, e.g. "in", "us"
    max_days_old: int  # only postings newer than this
    target_postings: int
    strategy: str  # human-readable description of how this plan was built
    exhausted: bool  # True when broaden had nothing left to widen
    title_variants: list[str]  # every title the plan may search, in order
    locations: list[str]  # every location the plan may search, in order ("" = whole country)
    steps: list[PlanStep]  # the full schedule, decided before fetching: step 0 first, then one per retry
    step: int  # index of the step the next fetch uses


class SearchLogEntry(TypedDict):
    attempt: int  # 1 = initial search, 2-3 = broadened retries
    strategy: str
    titles: list[str]  # title query actually sent
    location: str  # "" = whole country
    max_days_old: int
    fetched: int  # postings returned by the API in this attempt
    dropped_too_old: int  # removed by the 30-day created-date check
    duplicates_removed: int  # already seen (this attempt or earlier)
    new_unique: int
    total_unique: int  # cumulative unique postings after this attempt
    errors: list[str]
    chosen_by: str | None  # "model" or "plan (...reason...)"
    tool_args: dict[str, Any] | None  # arguments the tool was executed with
    cache_hit: bool
    captured_at: str | None  # when the (possibly cached) response was captured
    api_calls: int  # outbound Adzuna requests actually sent
    available_total: int | None  # Adzuna's total match count
    guardrail_notes: list[str]  # model arguments that were overridden, and why
    window_reference: str | None  # time the 30-day window counted back from (normally captured_at)
    window_note: str | None  # set when that was not the capture time, and why


class ScoutState(TypedDict, total=False):
    # --- Intake: what the user asked for -----------------------------------
    request: str  # original free-text request, never modified
    role: str | None
    location: str | None
    country: str | None  # Adzuna country code
    seniority: str | None  # from the request text only
    work_mode: str | None  # remote / hybrid / onsite (recorded; Adzuna search does not filter on it)
    currency: str | None  # only if the request states one; salaries are never converted
    request_extraction: dict[str, Any]  # intake LLM result, stored so resume never repeats the call
    intake_notes: list[str]  # how the request was interpreted (overwritten on each intake pass)

    # --- Human-in-the-loop -------------------------------------------------
    ambiguities: list[Ambiguity]  # what is still unclear; drives routing
    clarifying_questions: list[Question]  # questions for the current round
    clarification_answers: Annotated[list[QAPair], operator.add]  # Q&A history, appended
    clarification_rounds: int  # pauses so far; caps the loop
    assumptions: Annotated[list[str], operator.add]  # appended, never overwritten

    # --- Search --------------------------------------------------------------
    search_plan: SearchPlan
    review_plan: bool  # input flag: pause after planning so the user can approve or edit the plan
    plan_reviews: Annotated[list[PlanReview], operator.add]  # the user's plan decisions, appended
    broaden_count: int  # retries used (max 2)
    search_log: Annotated[list[SearchLogEntry], operator.add]  # one entry per fetch
    postings: list[dict[str, Any]]  # cumulative unique postings

    # --- Batched skill extraction (Send API) ------------------------------------
    relevance_exclusions: list[dict[str, Any]]  # {posting_id, title, reason}
    analysis_batches: list[dict[str, Any]]  # inputs sent to extract_skills, ~50 postings each
    skill_batches: Annotated[list[dict[str, Any]], operator.add]  # one result per batch, appended in parallel

    # --- Outputs -------------------------------------------------------------
    analysis: dict[str, Any]  # summary + MarketStatistics (JSON)
    brief: dict[str, Any] | None  # validated MarketBrief (JSON); None when no postings were found
    report_markdown: str  # rendered brief, or the no-results report
