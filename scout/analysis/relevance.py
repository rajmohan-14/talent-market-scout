"""Title helpers: seniority generalization and a conservative relevance check.

The relevance check only excludes a posting whose title shares NO meaningful
word with the requested role (or its seniority-free form). Anything that
shares a word is kept, so borderline titles ("Clinical Data Analyst",
"Business Analyst", "Data Scientist" for "Data Analyst") stay in the analysis.
Every exclusion is recorded with its reason and disclosed in the brief.
"""

from __future__ import annotations

import re

_SENIORITY = re.compile(
    r"\b(senior|sr\.?|junior|jr\.?|lead|principal|staff|entry[- ]level|mid[- ]level|"
    r"associate|trainee|i{1,3}|iv)\b", re.IGNORECASE)
_TOKEN = re.compile(r"[a-z0-9+#]+(?:\.[a-z0-9]+)*")
STOPWORDS = {"and", "of", "the", "for", "a", "an", "in", "at", "to", "with", "or", "on", "sr", "jr"}


def generalize_title(title: str) -> str:
    """'Senior Data Analyst II' -> 'Data Analyst'. Returns the input if nothing is removed."""
    general = " ".join(_SENIORITY.sub(" ", title).split())
    return general or title


def title_tokens(title: str) -> set[str]:
    return {t for t in _TOKEN.findall((title or "").lower()) if t not in STOPWORDS}


def relevance_reason(title: str, role: str) -> str | None:
    """None if the title is kept; otherwise the reason it is excluded."""
    # Compare seniority-free words only: "Senior" alone must not make "Senior Accountant"
    # relevant to "Senior Data Analyst".
    role_words = title_tokens(generalize_title(role))
    if not role_words:
        return None  # nothing to compare against: keep everything
    if title_tokens(generalize_title(title)) & role_words:
        return None
    return f"title shares no word with the requested role '{role}'"
