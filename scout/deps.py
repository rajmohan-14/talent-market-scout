"""External dependencies the graph needs, injected when the graph is built.

The graph never creates its own API clients or models. Tests inject a tool
backed by a fake client and (optionally) a fake model; the CLI injects the
real Adzuna-backed tool and the Groq model. Same graph, different wiring.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from langchain_core.tools import BaseTool

from scout.config import Settings


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Dependencies:
    settings: Settings
    search_tool: BaseTool  # the search_jobs @tool
    llm: Any | None = None  # chat model with bind_tools(); None -> planned arguments are used
    intake_llm: Any | None = None  # chat model with with_structured_output(); None -> rule-based intake
    skills_llm: Any | None = None  # batched skill extraction; None -> rule-based matching
    skills_fallback_llm: Any | None = None  # tried when skills_llm fails or returns malformed output
    data_origin: str = "live"  # "live" | "synthetic_fixture"
    now: Callable[[], datetime] = field(default=_utc_now)
