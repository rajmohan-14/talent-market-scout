"""Deterministic checks applied to whatever the intake LLM returns.

Python, not the model, decides what is accepted:
* role / location must be grounded in the request text (each word of the
  model's value starts a word in the request), so the model cannot invent a
  specialisation such as 'Software Engineer' for 'Engineer';
* country codes must be real ISO 3166-1 alpha-2 codes, and the search needs a
  country Adzuna covers;
* a currency must be a known ISO 4217 code AND be stated in the request;
* remote vs on-site conflicts are detected from the request text itself.
"""

from __future__ import annotations

import re

from scout.sources.adzuna_client import SUPPORTED_COUNTRIES

ISO_COUNTRIES = set("""
ad ae af ag ai al am ao aq ar as at au aw ax az ba bb bd be bf bg bh bi bj bl bm bn bo bq br bs bt bv bw by bz
ca cc cd cf cg ch ci ck cl cm cn co cr cu cv cw cx cy cz de dj dk dm do dz ec ee eg eh er es et fi fj fk fm fo fr
ga gb gd ge gf gg gh gi gl gm gn gp gq gr gs gt gu gw gy hk hm hn hr ht hu id ie il im in io iq ir is it je jm jo
jp ke kg kh ki km kn kp kr kw ky kz la lb lc li lk lr ls lt lu lv ly ma mc md me mf mg mh mk ml mm mn mo mp mq mr
ms mt mu mv mw mx my mz na nc ne nf ng ni nl no np nr nu nz om pa pe pf pg ph pk pl pm pn pr ps pt pw py qa re ro
rs ru rw sa sb sc sd se sg sh si sj sk sl sm sn so sr ss st sv sx sy sz tc td tf tg th tj tk tl tm tn to tr tt tv
tw tz ua ug um us uy uz va vc ve vg vi vn vu wf ws ye yt za zm zw""".split())
COUNTRY_ALIASES = {"uk": "gb"}  # common non-ISO spelling

CURRENCY_EVIDENCE = {  # ISO code -> words/symbols that count as the request stating it
    "INR": [r"\binr\b", "₹", r"\brupees?\b", r"\blakhs?\b", r"\blpa\b"],
    "USD": [r"\busd\b", r"\$", r"\bdollars?\b"],
    "GBP": [r"\bgbp\b", "£", r"\bpounds?\b", r"\bsterling\b"],
    "EUR": [r"\beur\b", "€", r"\beuros?\b"],
    "AUD": [r"\baud\b"], "CAD": [r"\bcad\b"], "SGD": [r"\bsgd\b"], "NZD": [r"\bnzd\b"],
    "ZAR": [r"\bzar\b", r"\brand\b"], "CHF": [r"\bchf\b"], "PLN": [r"\bpln\b"], "BRL": [r"\bbrl\b"],
    "MXN": [r"\bmxn\b"],
}

_REMOTE = re.compile(r"\bremote\b|\bwork from home\b|\bwfh\b", re.I)
_ONSITE = re.compile(r"\bon[- ]?site\b|\bin[- ]office\b|\boffice[- ]based\b|\bwork from office\b|\bwfo\b", re.I)
_HYBRID = re.compile(r"\bhybrid\b", re.I)
_SENIORITY_WORDS = [("intern", r"\bintern(ship)?\b"), ("junior", r"\bjunior\b|\bjr\.?\b|\bentry[- ]level\b"),
                    ("mid", r"\bmid[- ]level\b"), ("senior", r"\bsenior\b|\bsr\.?\b"),
                    ("lead", r"\blead\b"), ("principal", r"\bprincipal\b"), ("director", r"\bdirector\b")]
_WORD = re.compile(r"[a-z0-9+#]+")


def grounded(value: str | None, text: str) -> bool:
    """True if every word of `value` starts some word of `text` ('analyst' matches 'analysts')."""
    if not value:
        return False
    words = _WORD.findall(text.lower())
    return all(any(w.startswith(v) for w in words) for v in _WORD.findall(value.lower()))


def normalize_country(code: str | None) -> tuple[str | None, str | None]:
    """Return (valid ISO code or None, problem or None)."""
    if not code:
        return None, None
    c = COUNTRY_ALIASES.get(code.strip().lower(), code.strip().lower())
    if c not in ISO_COUNTRIES:
        return None, f"'{code}' is not a valid ISO 3166-1 country code"
    return c, None


def adzuna_supported(country: str | None) -> bool:
    return country in SUPPORTED_COUNTRIES


def currency_in_text(text: str) -> list[str]:
    """Currencies the request explicitly mentions."""
    return [code for code, pats in CURRENCY_EVIDENCE.items() if any(re.search(p, text, re.I) for p in pats)]


def validate_currency(code: str | None, text: str) -> tuple[str | None, str | None]:
    if not code:
        return None, None
    c = code.strip().upper()
    if c not in CURRENCY_EVIDENCE:
        return None, f"currency '{code}' is not a supported ISO 4217 code"
    if c not in currency_in_text(text):
        return None, f"currency '{c}' is not stated in the request"
    return c, None


def work_modes_in_text(text: str) -> set[str]:
    modes = set()
    if _REMOTE.search(text):
        modes.add("remote")
    if _ONSITE.search(text):
        modes.add("onsite")
    if _HYBRID.search(text):
        modes.add("hybrid")
    return modes


def work_mode_conflict(text: str) -> bool:
    """Remote AND on-site both requested is a conflict ('hybrid' alone is not)."""
    return {"remote", "onsite"} <= work_modes_in_text(text)


def seniority_in_text(text: str) -> str | None:
    for level, pattern in _SENIORITY_WORDS:
        if re.search(pattern, text, re.I):
            return level
    return None
