"""Plan one day of slots: 1 trend reel + 1 evergreen reel + 2 carousels + 1 LinkedIn."""
from __future__ import annotations

from datetime import date

from content_factory.calendar_director.evergreen_pool import EvergreenPool
from content_factory.calendar_director.types import (
    CarouselSlotPlan,
    DayPlan,
    LinkedinDrop,
    ReelSlotPlan,
    ScoredTrend,
)

WEEKDAY_TO_AUTHOR = {
    0: "personal",      # Mon
    1: "brand",  # Tue
    2: "personal",      # Wed
    3: "personal",      # Thu
    4: "brand",  # Fri
    5: "personal",      # Sat
    6: "brand",  # Sun
}

DEFAULT_CAROUSEL_STYLES = [
    "porcelain", "watercolor", "photoreal", "minimalist",
    "cinematic", "claymation", "vintage", "macro",
    "soft_illustrated", "anime", "candy", "oil_painting",
]


def _slugify(text: str, max_len: int = 32) -> str:
    keep = "".join(c.lower() if c.isalnum() else "_" for c in text)
    while "__" in keep:
        keep = keep.replace("__", "_")
    return keep.strip("_")[:max_len]


def _pick_style(*, exclude: list[str], pool: list[str]) -> str:
    for s in pool:
        if s not in exclude:
            return s
    return pool[0]


def _reel_from_trend(trend: ScoredTrend, target_date: date) -> ReelSlotPlan:
    keyword = _slugify(trend.candidate.title, max_len=12).upper()
    return ReelSlotPlan(
        slot_label=f"{target_date.strftime('%a').lower()}_09",
        ist_time_of_day="09:00",
        pillar="trend",
        reel_id=f"trend_{target_date.isoformat()}_{_slugify(trend.candidate.title)}_presenter",
        cta_keyword=keyword or "TREND",
        presenter_look_id="L1",  # placeholder; wardrobe ledger will rotate at spec-write time
        headline=trend.candidate.title,
        angle=trend.angle,
        is_trend=True,
        trend_source_url=trend.candidate.url,
        is_reference_style=False,
    )


def _reel_from_evergreen(item, target_date: date) -> ReelSlotPlan:
    return ReelSlotPlan(
        slot_label=f"{target_date.strftime('%a').lower()}_16",
        ist_time_of_day="16:00",
        pillar=item.pillar,
        reel_id=f"evergreen_{target_date.isoformat()}_{_slugify(item.headline)}_presenter",
        cta_keyword=item.cta_keyword,
        presenter_look_id="L1",
        headline=item.headline,
        angle="",
        is_trend=False,
        trend_source_url=None,
        is_reference_style=False,
    )


def _carousel_from_trend(trend: ScoredTrend, *, style: str) -> CarouselSlotPlan:
    return CarouselSlotPlan(
        slot_label="0930",
        ist_time_of_day="09:30",
        style=style,
        headline=trend.candidate.title,
        angle=trend.angle,
        is_trend=True,
        trend_source_url=trend.candidate.url,
    )


def _carousel_from_evergreen(item, *, style: str) -> CarouselSlotPlan:
    return CarouselSlotPlan(
        slot_label="1530",
        ist_time_of_day="15:30",
        style=style,
        headline=item.headline,
        angle="",
        is_trend=False,
        trend_source_url=None,
    )


def plan_day(
    *,
    target_date: date,
    trends: list[ScoredTrend],
    evergreen_pool: EvergreenPool,
    recent_carousel_styles: list[str],
    recent_evergreen_pillars: list[str],
    carousel_styles: list[str] = DEFAULT_CAROUSEL_STYLES,
) -> DayPlan:
    sorted_trends = sorted(trends, key=lambda s: s.score, reverse=True)

    reel_trend = _reel_from_trend(sorted_trends[0], target_date) if sorted_trends else None
    second_trend_for_carousel = (
        sorted_trends[1] if len(sorted_trends) > 1 else (sorted_trends[0] if sorted_trends else None)
    )

    evergreen_reel_item = evergreen_pool.pick_reel(recent_pillars=recent_evergreen_pillars)
    evergreen_carousel_item = evergreen_pool.pick_carousel(
        recent_pillars=recent_evergreen_pillars + [evergreen_reel_item.pillar]
    )

    style_trend = _pick_style(exclude=recent_carousel_styles, pool=carousel_styles)
    style_evergreen = _pick_style(
        exclude=recent_carousel_styles + [style_trend], pool=carousel_styles,
    )

    carousel_trend = (
        _carousel_from_trend(second_trend_for_carousel, style=style_trend)
        if second_trend_for_carousel
        else None
    )
    carousel_evergreen = _carousel_from_evergreen(evergreen_carousel_item, style=style_evergreen)

    author = WEEKDAY_TO_AUTHOR[target_date.weekday()]
    li_seed = sorted_trends[0].candidate.title if sorted_trends else evergreen_reel_item.headline
    linkedin = LinkedinDrop(author=author, topic_seed=li_seed, is_trend=bool(sorted_trends))

    return DayPlan(
        target_date=target_date,
        reel_trend=reel_trend,
        reel_evergreen=_reel_from_evergreen(evergreen_reel_item, target_date),
        carousel_trend=carousel_trend,
        carousel_evergreen=carousel_evergreen,
        linkedin=linkedin,
    )
