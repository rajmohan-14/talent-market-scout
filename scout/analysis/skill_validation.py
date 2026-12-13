"""Python checks on LLM-extracted skills. Nothing the model says is trusted as-is.

A skill proposed for a posting is accepted only if:
1. it looks like a skill (at most 40 characters and 4 words), and
2. it literally appears in THAT posting's text (case-insensitive, word
   boundaries that also work for 'C++', 'C#', '.NET'), or
3. it is a documented alias of a skill whose other spelling appears in the
   text (e.g. the model says 'PostgreSQL' and the text says 'Postgres').
The accepted value is the text's own wording, so evidence always points at
words that are really in the posting. Each normalized skill is kept at most
once per posting. Rejections are recorded with their reason.
"""

from __future__ import annotations

import re

from scout.analysis.skill_extraction import AMBIGUOUS_IN_TEXT
from scout.analysis.skills import _ALIAS_LOOKUP, SKILL_ALIASES, normalize_skill, skill_key
from scout.models.skills import SkillBatchExtraction

MAX_SKILL_CHARS = 40
MAX_SKILL_WORDS = 4
# Single generic words a model tends to return that are activities or domains, not specific skills.
# Multi-word skills ("project management", "data analysis") are not affected.
GENERIC_TERMS = {"analytics", "analysis", "reporting", "reports", "insights", "data", "technology",
                 "technologies", "business", "automation", "development", "solutions", "dashboards",
                 "ai", "innovation", "strategy", "operations", "management", "software", "engineering"}


def _pattern(phrase: str) -> re.Pattern:
    body = re.escape(phrase.strip()).replace(r"\ ", r"\s+")
    if len(phrase.strip()) <= 2:  # 'R', 'C', 'Go': exact case, and not inside 'R&D' or 'C-suite'
        return re.compile(rf"(?<![\w.+#&/-]){body}(?![\w+#&/-])")
    return re.compile(rf"(?<![\w.+#]){body}(?![\w+#])", re.IGNORECASE)


def locate_skill(skill: str, text: str) -> tuple[str | None, str]:
    """Return (wording found in the text, 'literal'|'alias') or (None, rejection reason)."""
    s = (skill or "").strip()
    if not s:
        return None, "empty"
    if len(s) > MAX_SKILL_CHARS or len(s.split()) > MAX_SKILL_WORDS:
        return None, "not a skill-like phrase"
    if s.lower() in GENERIC_TERMS:
        return None, "generic term, not a specific skill"
    if m := _pattern(s).search(text):
        return m.group(0), "literal"
    canonical = _ALIAS_LOOKUP.get(skill_key(s))
    if canonical:
        for variant in SKILL_ALIASES[canonical]:
            if variant in AMBIGUOUS_IN_TEXT:
                continue
            if m := _pattern(variant).search(text):
                return m.group(0), "alias"
    return None, "not found in the posting text"


def _dedupe_key(surface: str) -> str:
    return normalize_skill(surface) or skill_key(surface)


def validate_batch(output: SkillBatchExtraction, postings: list[dict]) -> dict:
    """Check one batch of model output against the batch's posting texts.

    Returns {"skills": {id: [wording in text, ...]}, "rejected": [...],
             "unknown_ids": [...], "missing_ids": [...]}.
    """
    text_by_id = {p["id"]: p["text"] or "" for p in postings}
    proposed: dict[str, list[str]] = {}
    unknown = []
    for item in output.postings:
        if item.posting_id not in text_by_id:
            unknown.append(item.posting_id)  # the model invented or altered an id
            continue
        proposed.setdefault(item.posting_id, []).extend(item.skills)

    skills: dict[str, list[str]] = {}
    rejected: list[dict] = []
    for pid, raw_skills in proposed.items():
        kept, seen = [], set()
        for raw in raw_skills:
            surface, how = locate_skill(raw, text_by_id[pid])
            if surface is None:
                rejected.append({"posting_id": pid, "skill": raw, "reason": how})
                continue
            key = _dedupe_key(surface)
            if key in seen:
                continue  # counted at most once per posting
            seen.add(key)
            kept.append(surface)
        skills[pid] = kept
    missing = [pid for pid in text_by_id if pid not in proposed]
    return {"skills": skills, "rejected": rejected, "unknown_ids": sorted(set(unknown)), "missing_ids": missing}
