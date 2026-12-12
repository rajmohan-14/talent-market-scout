"""Small text-normalization helpers shared by the analysis modules."""

from __future__ import annotations

import re

_SPACES = re.compile(r"\s+")
_COMPANY_SUFFIX = re.compile(
    r"\b(private limited|pvt\.? ltd\.?|pvt|limited|ltd\.?|inc\.?|llc|llp|corp\.?|corporation|co\.?)$"
)


def clean(text: str | None) -> str:
    """Lower-case, trim, collapse whitespace."""
    return _SPACES.sub(" ", (text or "").strip().lower())


def company_key(name: str | None) -> str:
    """Group spellings of one employer: 'Acme Pvt. Ltd.' == 'ACME' == 'acme limited'."""
    key = re.sub(r"[,()]", " ", clean(name))
    key = _SPACES.sub(" ", key).strip()
    previous = None
    while previous != key:  # strip stacked suffixes like 'private limited'
        previous = key
        key = _COMPANY_SUFFIX.sub("", key).strip(" .")
    return key
