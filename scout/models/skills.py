"""Structured output schema for LLM skill extraction (one call per batch of postings).

The model returns posting_id -> skills, copied from that posting's text. Python
(scout/analysis/skill_validation.py) then keeps only skills that literally
appear in the posting text, so a model guess can never reach the statistics.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class PostingSkills(BaseModel):
    posting_id: str = Field(description="The posting_id exactly as given")
    skills: list[str] = Field(default_factory=list, max_length=40,
                              description="Skills the posting asks for, copied exactly as written in its text")


class SkillBatchExtraction(BaseModel):
    postings: list[PostingSkills] = Field(description="One entry per posting_id you were given")


SKILLS_SYSTEM_PROMPT = (
    "You extract the specific skills that job postings ask for: programming languages, tools, platforms, "
    "databases, frameworks, methods, certifications and named soft skills (e.g. 'stakeholder management'). "
    "Do not return generic activities or domains on their own, such as 'analytics', 'reporting', 'insights', "
    "'AI' or 'automation'. For each posting, copy skills exactly as written in that posting's text. Use only the "
    "text given; never add a skill that is not written there, even if it is typical for the role. Return every "
    "posting_id you were given, with an empty list when the text names no specific skills."
)
