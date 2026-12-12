"""Remove duplicate postings and report what was removed.

Rules:
1. same_id      - identical id: always the same posting.
2. same_content - different ids, but title, company, location AND description
                  all match after normalization (e.g. a job syndicated twice).

We deliberately do NOT merge on title + company + location alone: large
employers often advertise several identical openings, and merging them would
undercount demand. Without a description we cannot tell, so we keep both.
"""

from __future__ import annotations

from scout.analysis.text import clean, company_key
from scout.models.posting import JobPosting
from scout.models.stats import DedupeReport, DuplicateRecord


def _content_key(p: JobPosting) -> tuple[str, str, str, str] | None:
    if not p.description or not p.description.strip():
        return None
    return (clean(p.title), company_key(p.company), clean(p.location), clean(p.description))


def dedupe(postings: list[JobPosting]) -> tuple[list[JobPosting], DedupeReport]:
    kept: list[JobPosting] = []
    by_id: dict[str, str] = {}
    by_content: dict[tuple, str] = {}
    duplicates: list[DuplicateRecord] = []

    for p in postings:
        if p.id in by_id:
            duplicates.append(DuplicateRecord(duplicate_id=p.id, kept_id=by_id[p.id], reason="same_id"))
            continue
        key = _content_key(p)
        if key is not None and key in by_content:
            duplicates.append(DuplicateRecord(duplicate_id=p.id, kept_id=by_content[key], reason="same_content"))
            by_id[p.id] = by_content[key]
            continue
        kept.append(p)
        by_id[p.id] = p.id
        if key is not None:
            by_content[key] = p.id

    report = DedupeReport(input_count=len(postings), kept_count=len(kept), duplicates=duplicates)
    return kept, report
