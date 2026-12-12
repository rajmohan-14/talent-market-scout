"""Small text-normalization helpers shared by the analysis modules."""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal

_SPACES = re.compile(r"\s+")


def fmt_pct(fraction: float) -> str:
    """0.675 -> '68%'. Rounds half UP (Python's format() rounds half to even: 66.5 -> 66)."""
    value = Decimal(str(fraction)) * 100
    return f"{value.quantize(Decimal('1'), rounding=ROUND_HALF_UP)}%"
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


def pl(n: int, singular: str, plural: str | None = None) -> str:
    """pl(1, 'posting') -> '1 posting'; pl(3, 'posting') -> '3 postings'."""
    return f"{n} {singular if n == 1 else (plural or singular + 's')}"
