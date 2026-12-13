"""Adzuna HTTP client: call budget, local cache, timeouts and safe errors.

Design decisions (each one is tested in tests/test_adzuna_client.py):

* Call budget. Every OUTBOUND request is recorded in a ledger file BEFORE it is
  sent (a request that times out may still have been counted by Adzuna). A
  request is refused if it would leave fewer than `reserve` calls of the
  account's `total` allowance, or exceed the per-run cap.
* Cache. Responses are cached on disk keyed by the search parameters (never
  the credentials). A cache hit makes no request and records nothing.
* Credentials. app_id / app_key travel only in the request query string. They
  are scrubbed from cached responses, and errors never include the URL: httpx
  exceptions carry the full URL, so they are re-raised `from None` with a
  short, safe message.
* Retries. Timeouts and 5xx are retried at most `max_http_retries` times (each
  retry is a counted call). 429 is NOT retried automatically, because every
  attempt spends budget.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import logging

import httpx

from scout.config import PROJECT_ROOT

# httpx logs every request URL at INFO level, and Adzuna puts app_id/app_key in the
# query string. Keep that logger quiet even if an app enables INFO logging.
logging.getLogger("httpx").setLevel(logging.WARNING)

BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
SUPPORTED_COUNTRIES = ("at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb", "in",
                       "it", "mx", "nl", "nz", "pl", "sg", "us", "za")


class AdzunaError(RuntimeError):
    """Safe, credential-free error for callers and the brief's run notes."""


class BudgetExceeded(AdzunaError):
    pass


@dataclass
class CallBudget:
    """File-backed count of outbound Adzuna requests."""

    ledger: Path
    total: int = 25
    reserve: int = 6
    run_cap: int = 3  # max outbound calls in one agent run (1 search + 2 retries)
    allow_reserve: bool = False  # explicit opt-in to spend the reserved calls
    run_calls: int = 0

    def used(self) -> int:
        if not self.ledger.exists():
            return 0
        return sum(1 for line in self.ledger.read_text().splitlines() if line.startswith("adzuna\t"))

    def remaining(self) -> int:
        return self.total - self.used()

    def check(self) -> None:
        if self.run_calls >= self.run_cap:
            raise BudgetExceeded(f"Per-run Adzuna call cap reached ({self.run_cap}); no request sent.")
        left = self.remaining()
        if left <= 0:
            raise BudgetExceeded("Adzuna call allowance exhausted; no request sent.")
        if not self.allow_reserve and left - 1 < self.reserve:
            raise BudgetExceeded(
                f"Refused: {left} Adzuna calls left and {self.reserve} are reserved. "
                "Re-run with the reserve explicitly allowed to spend them.")

    def record(self, note: str) -> None:
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.ledger.open("a") as f:
            f.write(f"adzuna\t{stamp}\t{note}\n")
        self.run_calls += 1


@dataclass
class FetchOutcome:
    data: dict[str, Any] | None
    cache_hit: bool
    captured_at: str | None
    api_calls: int  # outbound requests actually sent for this fetch
    error: str | None = None


@dataclass
class AdzunaClient:
    app_id: str
    app_key: str
    budget: CallBudget
    cache_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "runs" / "cache" / "adzuna")
    cache_ttl_hours: float = 24.0
    timeout_s: float = 15.0
    max_http_retries: int = 1
    transport: httpx.BaseTransport | None = None  # injected in tests (httpx.MockTransport)
    sleep: Callable[[float], None] = time.sleep

    # ---- cache -------------------------------------------------------------
    @staticmethod
    def cache_key(country: str, params: dict[str, Any]) -> str:
        canonical = json.dumps({"country": country, **params}, sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:24]

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _read_cache(self, key: str) -> dict | None:
        path = self._cache_path(key)
        if not path.exists():
            return None
        problem = None
        try:
            entry = json.loads(path.read_text())
            raw = entry.get("captured_at") if isinstance(entry, dict) else None
            captured = datetime.fromisoformat(raw) if isinstance(raw, str) else None
        except ValueError:  # corrupt JSON or an unparseable timestamp
            problem, captured = "is not readable", None
        else:
            if raw is None:
                problem = "has no capture time"
            elif captured is None:
                problem = "has an unreadable capture time"
        now = datetime.now(timezone.utc)
        if problem is None and captured.tzinfo is None:
            problem = "has a capture time without a timezone"
        if problem is None and captured - now > timedelta(minutes=5):
            problem = "has a capture time in the future"
        if problem:
            # Without a trustworthy capture time the entry's age and 30-day window cannot be checked.
            # Refuse rather than guess, and do not fall through to a paid request.
            raise AdzunaError(f"Cached Adzuna response {path.name} {problem}; it was not used and no request "
                              f"was sent. Delete that file to fetch fresh data.")
        if now - captured > timedelta(hours=self.cache_ttl_hours):
            return None
        return entry

    def _write_cache(self, key: str, country: str, params: dict, data: dict) -> str:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        captured = datetime.now(timezone.utc).isoformat(timespec="seconds")
        entry = {"captured_at": captured, "country": country, "params": params, "response": data}
        self._cache_path(key).write_text(json.dumps(entry, ensure_ascii=False))
        return captured

    # ---- scrubbing -----------------------------------------------------------
    def scrub(self, data: Any) -> Any:
        """Remove credentials and tracking from a response before it is stored or returned."""
        text = json.dumps(data, ensure_ascii=False)
        for secret in (self.app_id, self.app_key):
            if secret:
                text = text.replace(secret, "<REDACTED>")
        clean = json.loads(text)
        for r in clean.get("results", []) if isinstance(clean, dict) else []:
            if isinstance(r, dict):
                r.pop("adref", None)
                if isinstance(r.get("redirect_url"), str):
                    r["redirect_url"] = r["redirect_url"].split("?", 1)[0]
        return clean

    # ---- request -------------------------------------------------------------
    def search(self, country: str, params: dict[str, Any], use_cache: bool = True) -> FetchOutcome:
        if country not in SUPPORTED_COUNTRIES:
            raise AdzunaError(f"Unsupported Adzuna country code {country!r}.")
        key = self.cache_key(country, params)
        if use_cache and (hit := self._read_cache(key)):
            return FetchOutcome(data=hit["response"], cache_hit=True, captured_at=hit["captured_at"], api_calls=0)

        query = {"app_id": self.app_id, "app_key": self.app_key, "content-type": "application/json", **params}
        url = BASE_URL.format(country=country, page=1)
        calls, last_error = 0, None
        with httpx.Client(timeout=self.timeout_s, transport=self.transport) as http:
            for attempt in range(self.max_http_retries + 1):
                try:
                    self.budget.check()  # refuses before anything is sent
                except BudgetExceeded as e:
                    if attempt == 0:
                        raise
                    return FetchOutcome(None, False, None, calls, f"{last_error}; retry not sent: {e}")
                self.budget.record(f"/jobs/{country}/search/1 what={params.get('what')!r} where={params.get('where')!r}")
                calls += 1
                try:
                    resp = http.get(url, params=query)
                except httpx.TimeoutException:
                    last_error = f"Adzuna request timed out after {self.timeout_s:.0f}s"
                except httpx.HTTPError as e:
                    last_error = f"Adzuna network error ({type(e).__name__})"
                else:
                    if resp.status_code == 200:
                        try:
                            data = self.scrub(resp.json())
                        except ValueError:
                            return FetchOutcome(None, False, None, calls, "Adzuna returned invalid JSON")
                        captured = self._write_cache(key, country, params, data)
                        return FetchOutcome(data, False, captured, calls)
                    if resp.status_code == 429:
                        return FetchOutcome(None, False, None, calls,
                                            "Adzuna rate limit hit (HTTP 429); not retried to protect the call budget")
                    if resp.status_code in (401, 403):
                        return FetchOutcome(None, False, None, calls,
                                            f"Adzuna rejected the credentials (HTTP {resp.status_code})")
                    if resp.status_code < 500:
                        return FetchOutcome(None, False, None, calls,
                                            f"Adzuna rejected the request (HTTP {resp.status_code})")
                    last_error = f"Adzuna server error (HTTP {resp.status_code})"
                if attempt < self.max_http_retries:
                    self.sleep(2 ** attempt)
        return FetchOutcome(None, False, None, calls, f"{last_error}; gave up after {calls} attempt(s)")
