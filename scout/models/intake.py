"""Structured output schema for the LLM intake step.

The model fills this schema (via LangChain with_structured_output); it never
returns free text that we parse. Every field is then checked in Python
(scout/intake_validation.py) before it is used.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Seniority = Literal["intern", "junior", "mid", "senior", "lead", "principal", "director"]
WorkMode = Literal["remote", "hybrid", "onsite"]


class IntakeExtraction(BaseModel):
    """Fields extracted from a hiring request. Use null for anything the request does not state."""

    role: str | None = Field(None, description="Job title as written in the request, WITHOUT seniority words. "
                                                "null if no role is stated.")
    seniority: Seniority | None = Field(None, description="Seniority only if the request states it.")
    location: str | None = Field(None, description="City, state or region as written in the request. "
                                                    "null if no location is stated.")
    country_code: str | None = Field(None, description="ISO 3166-1 alpha-2 code (lowercase) of the country of the "
                                                        "location, e.g. 'in' for Bangalore, 'us' for Texas. "
                                                        "null if it cannot be determined.")
    work_mode: WorkMode | None = Field(None, description="Only if the request states remote, hybrid or on-site.")
    currency: str | None = Field(None, description="ISO 4217 code only if the request explicitly mentions a "
                                                    "currency, e.g. 'USD'. null otherwise.")


INTAKE_SYSTEM_PROMPT = (
    "You extract structured fields from a recruiter's hiring request for a job-market analysis. "
    "Copy the role and location as written in the request. Use null for anything the request does not state; "
    "never guess a role, seniority, work mode or currency. You may give the country code of a clearly named "
    "location. Do not ask questions and do not add commentary."
)
