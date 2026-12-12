"""Confidence labels are computed by rule, never chosen by the LLM.

    High   : support >= high_min_support AND data quality is good
    Medium : support >= medium_min_support (or High-sized evidence with limited quality)
    Low    : support <  medium_min_support

The same function is used by the brief builder (to assign labels) and by the
MarketBrief validator (to reject labels that break the stored rules).
"""

from __future__ import annotations

from typing import Literal

from scout.config import ConfidenceThresholds

Confidence = Literal["High", "Medium", "Low"]
DataQuality = Literal["good", "limited"]


def confidence_for(support: int, data_quality: DataQuality, t: ConfidenceThresholds) -> Confidence:
    if support >= t.high_min_support and data_quality == "good":
        return "High"
    if support >= t.medium_min_support:
        return "Medium"
    return "Low"
