"""Long-term memory: user preferences remembered across runs with a LangGraph Store.

What is remembered: the currency and work mode a user STATES (in the request text or in a
clarifying answer, after the usual Python validation). Nothing inferred is saved.

How it is used: when a later request does not state a currency or work mode, the intake node fills
it from the store and says so in the run notes ("from your saved preferences"). A value stated in
the request always wins and replaces the saved one. Preferences never change the search itself or
convert any salary; they are recorded like a stated preference, and the brief notes when the pay
band is in a different currency from the preferred one.

Where it lives: a LangGraph Store passed to graph.compile(store=...). The CLI and the dashboard
use the official SqliteStore at runs/memory.sqlite (git-ignored), so preferences survive between
separate runs and processes; tests use InMemoryStore. Namespace: ("preferences", <user_id>), with
user_id from config["configurable"]["user_id"] (default "local-user").
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from langgraph.config import get_config, get_store
from langgraph.store.base import BaseStore

from scout.config import PROJECT_ROOT

MEMORY_PATH = PROJECT_ROOT / "runs" / "memory.sqlite"
PREFERENCE_KEYS = ("currency", "work_mode")
DEFAULT_USER = "local-user"


def namespace(user_id: str) -> tuple[str, str]:
    return ("preferences", user_id)


def current_user() -> str:
    try:
        return str(get_config().get("configurable", {}).get("user_id") or DEFAULT_USER)
    except RuntimeError:  # outside a graph run
        return DEFAULT_USER


def active_store() -> BaseStore | None:
    """The store the graph was compiled with, or None (memory off)."""
    try:
        return get_store()
    except RuntimeError:  # outside a graph run
        return None


def load_preferences(store: BaseStore | None, user_id: str) -> dict[str, dict]:
    """{key: {"value", "from_request", "saved_at"}} for the remembered keys."""
    if store is None:
        return {}
    out = {}
    for key in PREFERENCE_KEYS:
        item = store.get(namespace(user_id), key)
        if item is not None and item.value.get("value"):
            out[key] = dict(item.value)
    return out


def save_preferences(store: BaseStore | None, user_id: str, stated: dict[str, str | None], request: str,
                     now: datetime | None = None) -> list[str]:
    """Save values the user stated in this run; returns the keys saved."""
    if store is None:
        return []
    saved = []
    stamp = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    for key in PREFERENCE_KEYS:
        value = stated.get(key)
        if value:
            store.put(namespace(user_id), key, {"value": value, "from_request": request, "saved_at": stamp})
            saved.append(key)
    return saved


def forget_preferences(store: BaseStore, user_id: str = DEFAULT_USER) -> int:
    removed = 0
    for key in PREFERENCE_KEYS:
        if store.get(namespace(user_id), key) is not None:
            store.delete(namespace(user_id), key)
            removed += 1
    return removed


@contextmanager
def open_store(path: Path = MEMORY_PATH) -> Iterator[BaseStore]:
    """The persistent store used by the CLI and the dashboard."""
    from langgraph.store.sqlite import SqliteStore

    path.parent.mkdir(parents=True, exist_ok=True)
    with SqliteStore.from_conn_string(str(path)) as store:
        store.setup()
        yield store
