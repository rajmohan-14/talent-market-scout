"""External dependencies the graph needs, injected when the graph is built.

Injecting the job source (and later the LLM) instead of importing it inside
nodes lets tests run the real graph against a fake source, offline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from scout.config import Settings
from scout.state import SearchPlan


@dataclass
class FetchResult:
    postings: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class JobSource(Protocol):
    def __call__(self, plan: SearchPlan) -> FetchResult: ...


@dataclass
class Dependencies:
    settings: Settings
    job_source: JobSource
