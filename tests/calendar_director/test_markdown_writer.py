# tests/calendar_director/test_markdown_writer.py
from datetime import date

from content_factory.calendar_director.markdown_writer import render_calendar
from content_factory.calendar_director.types import (
    CarouselSlotPlan, DayPlan, LinkedinDrop, ReelSlotPlan,
)


def _plan(d, headline_trend, headline_evergreen, style_trend, style_evergreen):
    return DayPlan(
        target_date=d,
        reel_trend=ReelSlotPlan(
            slot_label="x", ist_time_of_day="09:00", pillar="trend",
            reel_id="r1", cta_keyword="K", presenter_look_id="L1",
            headline=headline_trend, angle="x", is_trend=True,
            trend_source_url="u", is_reference_style=False,
        ),
        reel_evergreen=ReelSlotPlan(
            slot_label="y", ist_time_of_day="16:00", pillar="diet",
            reel_id="r2", cta_keyword="K2", presenter_look_id="L2",
            headline=headline_evergreen, angle="", is_trend=False,
            trend_source_url=None, is_reference_style=False,
        ),
        carousel_trend=CarouselSlotPlan(
            slot_label="0930", ist_time_of_day="09:30", style=style_trend,
            headline=headline_trend, angle="x", is_trend=True, trend_source_url="u",
        ),
        carousel_evergreen=CarouselSlotPlan(
            slot_label="1530", ist_time_of_day="15:30", style=style_evergreen,
            headline=headline_evergreen, angle="", is_trend=False, trend_source_url=None,
        ),
        linkedin=LinkedinDrop(author="personal", topic_seed=headline_trend, is_trend=True),
    )


def test_renders_quoted_topic_per_carousel_row():
    plans = [_plan(date(2026, 5, 25), "levain rename", "Strength routine",
                   "porcelain", "watercolor")]
    md = render_calendar(plans)
    assert '"levain rename"' in md
    assert '"Strength routine"' in md
    assert "porcelain" in md
    assert "watercolor" in md


def test_em_dashes_stripped():
    plans = [_plan(date(2026, 5, 25), "Topic — with em dash",
                   "Topic — also dash", "porcelain", "watercolor")]
    md = render_calendar(plans)
    assert "—" not in md
    assert "Topic, with em dash" in md or "Topic with em dash" in md
