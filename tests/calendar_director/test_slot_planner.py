# tests/calendar_director/test_slot_planner.py
from datetime import date, datetime, timezone

from content_factory.calendar_director.evergreen_pool import (
    EvergreenItem,
    EvergreenPool,
)
from content_factory.calendar_director.slot_planner import plan_day
from content_factory.calendar_director.types import ScoredTrend, TrendCandidate

CAROUSEL_STYLES = [
    "porcelain", "watercolor", "photoreal", "minimalist",
    "cinematic", "claymation", "vintage", "macro",
    "soft_illustrated", "anime", "candy", "oil_painting",
]


def _trend(title, score):
    c = TrendCandidate(
        source="google_news", external_id=title, title=title, body="",
        url="https://example.com", author=None, engagement=0,
        posted_at=datetime.now(timezone.utc), raw={},
    )
    return ScoredTrend(candidate=c, score=score, matched_topics=["sourdough"], angle="x")


def _pool():
    return EvergreenPool(items=[
        EvergreenItem(pillar="diet", headline="Diet evergreen", cta_keyword="DIET"),
        EvergreenItem(pillar="hair_care", headline="Hair evergreen", cta_keyword="HAIR"),
        EvergreenItem(pillar="fitness", headline="Fitness evergreen", cta_keyword="FIT"),
    ])


def test_plan_day_uses_top_trend_and_an_evergreen_for_each_slot_type():
    trends = [_trend("levain rename", 0.95), _trend("Espresso", 0.85)]
    plan = plan_day(
        target_date=date(2026, 5, 25),  # Monday
        trends=trends,
        evergreen_pool=_pool(),
        recent_carousel_styles=["candy", "oil_painting", "chocolate"],
        recent_evergreen_pillars=[],
        carousel_styles=CAROUSEL_STYLES,
    )
    assert plan.reel_trend is not None
    assert plan.reel_trend.headline == "levain rename"
    assert plan.reel_evergreen.headline.endswith("evergreen")
    assert plan.carousel_trend is not None
    assert plan.carousel_evergreen is not None
    assert plan.carousel_trend.style != plan.carousel_evergreen.style
    assert plan.carousel_trend.style not in {"candy", "oil_painting", "chocolate"}


def test_dry_signal_falls_back_to_evergreen_only():
    plan = plan_day(
        target_date=date(2026, 5, 25),
        trends=[],
        evergreen_pool=_pool(),
        recent_carousel_styles=[],
        recent_evergreen_pillars=[],
        carousel_styles=CAROUSEL_STYLES,
    )
    assert plan.reel_trend is None
    assert plan.carousel_trend is None
    assert plan.reel_evergreen is not None
    assert plan.carousel_evergreen is not None


def test_linkedin_author_rotation():
    # 2026-05-25 is a Monday
    plan = plan_day(
        target_date=date(2026, 5, 25),
        trends=[_trend("t", 0.9)],
        evergreen_pool=_pool(),
        recent_carousel_styles=[],
        recent_evergreen_pillars=[],
        carousel_styles=CAROUSEL_STYLES,
    )
    weekday_to_author = {
        0: "personal",      # Mon
        1: "brand", # Tue
        2: "personal",      # Wed
        3: "personal",      # Thu
        4: "brand", # Fri
        5: "personal",      # Sat
        6: "brand", # Sun
    }
    assert plan.linkedin.author == weekday_to_author[date(2026, 5, 25).weekday()]
