"""The jobs API exposed as a LangChain @tool.

How model-driven tool calling works here:
1. `make_search_jobs_tool(client)` builds a @tool whose arguments are a
   Pydantic schema (SearchJobsArgs). LangChain turns that schema into the JSON
   schema the model sees.
2. The fetch node binds the tool to the Groq model (`llm.bind_tools([tool])`)
   and describes the search plan in a prompt.
3. The model replies with a tool call: the tool's name plus arguments it chose.
4. Our code validates those arguments, enforces the plan's guardrails, and
   executes the tool. The model never makes HTTP requests itself.

The tool uses response_format="content_and_artifact": the short `content`
string is what a model would read back; the `artifact` carries the mapped
postings and fetch metadata for the graph, so large data never passes through
the model.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

from scout.config import Settings
from scout.sources.adzuna_client import SUPPORTED_COUNTRIES, AdzunaClient, AdzunaError
from scout.sources.adzuna_mapper import map_response

MAX_RESULTS_PER_CALL = 50
MAX_DAYS_OLD = 30


class SearchJobsArgs(BaseModel):
    """Arguments for one Adzuna search (one outbound call, at most 50 postings)."""

    title: str = Field(min_length=2, max_length=80, description="Job title keywords, e.g. 'Data Analyst'")
    location: str = Field("", max_length=80, description="City or region; empty string searches the whole country")
    country: str = Field(description="Adzuna country code, e.g. 'in' for India, 'us' for the United States")
    max_days_old: int = Field(MAX_DAYS_OLD, ge=1, le=MAX_DAYS_OLD, description="Only postings newer than this")
    results_per_page: int = Field(MAX_RESULTS_PER_CALL, ge=1, le=MAX_RESULTS_PER_CALL)

    @field_validator("country")
    @classmethod
    def _supported(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in SUPPORTED_COUNTRIES:
            raise ValueError(f"unsupported country {v!r}")
        return v

    @field_validator("title", "location")
    @classmethod
    def _strip(cls, v: str) -> str:
        return " ".join(v.split())


def recency_reference(captured_at: str | None, now: Any = None) -> tuple[datetime, str | None]:
    """Point in time the 30-day window counts back from, and a note if it is not the capture time.

    Normally this is the moment Adzuna returned the response (its capture time):
    effectively now for a live call, the original capture for a cached one, so a
    rerun does not drop postings the response held. If the capture time is
    missing, unreadable or in the future, the current time is used instead and
    the returned note says so; the caller records it. It is never replaced silently.
    """
    current = now or datetime.now(timezone.utc)
    stamp = current.isoformat(timespec="seconds")
    if not captured_at:
        return current, f"the response has no capture time, so the 30-day window was measured from the run time ({stamp})"
    try:
        captured = datetime.fromisoformat(captured_at)
    except ValueError:
        return current, (f"the response's capture time ({captured_at!r}) is not a timestamp, so the 30-day "
                         f"window was measured from the run time ({stamp})")
    if captured.tzinfo is None:
        captured = captured.replace(tzinfo=timezone.utc)  # stored without zone: read as UTC, and say so
        if captured > current:
            return current, (f"the response's capture time ({captured_at}) is later than the run time, so the "
                             f"30-day window was measured from the run time ({stamp})")
        return captured, f"the response's capture time ({captured_at}) has no timezone and was read as UTC"
    if captured > current:
        return current, (f"the response's capture time ({captured_at}) is later than the run time, so the "
                         f"30-day window was measured from the run time ({stamp})")
    return captured, None


def make_search_jobs_tool(client: AdzunaClient, settings: Settings, now: Any = None):
    """Build the search_jobs tool around a configured client (dependency injection)."""

    @tool("search_jobs", args_schema=SearchJobsArgs, response_format="content_and_artifact")
    def search_jobs(title: str, location: str, country: str, max_days_old: int = MAX_DAYS_OLD,
                    results_per_page: int = MAX_RESULTS_PER_CALL) -> tuple[str, dict]:
        """Search real job postings on Adzuna for a job title in a location (one API call, max 50 results, last 30 days)."""
        params = {"what": title, "results_per_page": results_per_page, "max_days_old": max_days_old}
        if location:
            params["where"] = location
        artifact: dict[str, Any] = {"params": params, "country": country, "postings": [],
                                    "available_total": None, "cache_hit": False, "captured_at": None,
                                    "api_calls": 0, "fetched": 0, "dropped_too_old": 0,
                                    "mapping_skipped": 0, "error": None,
                                    "window_reference": None, "window_note": None}
        try:
            outcome = client.search(country, params)
        except AdzunaError as e:  # includes BudgetExceeded: nothing was sent
            artifact["error"] = str(e)
            return f"search failed: {e}", artifact
        artifact.update(cache_hit=outcome.cache_hit, captured_at=outcome.captured_at, api_calls=outcome.api_calls)
        if outcome.error or outcome.data is None:
            artifact["error"] = outcome.error or "no data returned"
            return f"search failed: {artifact['error']}", artifact

        postings, report = map_response(outcome.data, country, settings)
        # Second layer of the 30-day rule: enforce it on `created` ourselves,
        # measured from when Adzuna returned the data, so a cached rerun keeps
        # exactly the postings the original response held.
        reference, window_note = recency_reference(outcome.captured_at, now)
        cutoff = reference - timedelta(days=max_days_old)
        recent = [p for p in postings if p.created is not None and p.created >= cutoff]
        artifact.update(
            postings=[p.model_dump(mode="json") for p in recent],
            available_total=outcome.data.get("count"),
            fetched=len(outcome.data.get("results") or []),
            dropped_too_old=len(postings) - len(recent),
            mapping_skipped=len(report.skipped),
            window_reference=reference.isoformat(timespec="seconds"), window_note=window_note,
        )
        source = "cache" if outcome.cache_hit else "Adzuna API"
        return (f"{len(recent)} postings from the last {max_days_old} days for '{title}' in "
                f"'{location or country}' ({source}; {outcome.data.get('count')} matches in total)."), artifact

    return search_jobs
