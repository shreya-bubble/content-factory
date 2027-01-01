"""Shared dataclasses for the Calendar Director pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any


@dataclass
class TrendCandidate:
    source: str            # "reddit" | "google_news" | "x" | "instagram"
    external_id: str
    title: str
    body: str
    url: str
    author: str | None
    engagement: int
    posted_at: datetime
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoredTrend:
    candidate: TrendCandidate
    score: float
    matched_topics: list[str]
    angle: str
    reject_reason: str | None = None


@dataclass
class ReelSlotPlan:
    slot_label: str        # "wed_09" / "wed_16"
    ist_time_of_day: str   # "09:00" / "16:00"
    pillar: str
    reel_id: str
    cta_keyword: str
    presenter_look_id: str
    headline: str
    angle: str
    is_trend: bool
    trend_source_url: str | None
    is_reference_style: bool


@dataclass
class CarouselSlotPlan:
    slot_label: str        # "0930" / "1530"
    ist_time_of_day: str
    style: str             # porcelain / watercolor / ...
    headline: str
    angle: str
    is_trend: bool
    trend_source_url: str | None


@dataclass
class LinkedinDrop:
    author: str            # "brand" | "personal"
    topic_seed: str
    is_trend: bool


@dataclass
class DayPlan:
    target_date: date
    reel_trend: ReelSlotPlan | None
    reel_evergreen: ReelSlotPlan
    carousel_trend: CarouselSlotPlan | None
    carousel_evergreen: CarouselSlotPlan
    linkedin: LinkedinDrop
