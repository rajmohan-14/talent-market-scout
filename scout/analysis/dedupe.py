"""Remove duplicate postings, merging what each copy knows, and report it.

Rules:
1. same_id      - identical id: always the same posting.
2. same_content - different ids, but title, company, location AND description
                  all match after normalization (e.g. a job syndicated twice).

We deliberately do NOT merge on title + company + location alone: large
employers often advertise several identical openings, and merging them would
undercount demand. Without a description we cannot tell, so we keep both.

Merging: the first copy is kept. Any field that is empty there but filled in a
later copy is filled in (e.g. a salary only the second copy carries). Skills
are unioned. When both copies have DIFFERENT non-empty values, the first copy's
value is kept and the field is reported as a conflict - never silently
overwritten.
"""

from __future__ import annotations

from scout.analysis.text import clean, company_key
from scout.models.posting import JobPosting
from scout.models.stats import DedupeReport, DuplicateRecord


def _content_key(p: JobPosting) -> tuple[str, str, str, str] | None:
    if not p.description or not p.description.strip():
        return None
    return (clean(p.title), company_key(p.company), clean(p.location), clean(p.description))


def _empty(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip()) or value == []


def merge_postings(kept: JobPosting, dup: JobPosting) -> tuple[JobPosting, list[str], list[str]]:
    """Return (merged, filled_fields, conflicting_fields)."""
    updates, filled, conflicts = {}, [], []
    for name in JobPosting.model_fields:
        if name == "id":
            continue
        a, b = getattr(kept, name), getattr(dup, name)
        if _empty(b) or a == b:
            continue
        if _empty(a):
            updates[name] = b
            filled.append(name)
        elif name == "skills_raw":
            extra = [s for s in b if s not in a]
            if extra:
                updates[name] = list(a) + extra
                filled.append(name)
        else:
            conflicts.append(name)
    return kept.model_copy(update=updates), filled, conflicts


def dedupe(postings: list[JobPosting]) -> tuple[list[JobPosting], DedupeReport]:
    kept: list[JobPosting] = []
    index_of: dict[str, int] = {}  # any seen id -> index in kept
    by_content: dict[tuple, int] = {}
    duplicates: list[DuplicateRecord] = []

    for p in postings:
        reason, idx = None, None
        if p.id in index_of:
            reason, idx = "same_id", index_of[p.id]
        else:
            key = _content_key(p)
            if key is not None and key in by_content:
                reason, idx = "same_content", by_content[key]
        if reason is not None:
            merged, filled, conflicts = merge_postings(kept[idx], p)
            kept[idx] = merged
            index_of.setdefault(p.id, idx)
            duplicates.append(DuplicateRecord(duplicate_id=p.id, kept_id=merged.id, reason=reason,
                                              filled_fields=filled, conflicting_fields=conflicts))
            continue
        index_of[p.id] = len(kept)
        key = _content_key(p)
        if key is not None:
            by_content[key] = len(kept)
        kept.append(p)

    return kept, DedupeReport(input_count=len(postings), kept_count=len(kept), duplicates=duplicates)
