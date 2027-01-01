"""Tests for the 3+1 carousel-per-day assignment pass."""

from __future__ import annotations

from datetime import date

from content_factory.planning.calendar_parser import (
    CalendarRow,
    _assign_carousel_slot_templates,
)


def _row(d: date, template: str = "carousel", handle: str = "instagram_brand"):
    r = CalendarRow(
        date=d,
        channel_raw="Instagram",
        handle_raw="@instagram",
        format_raw="carousel",
        content="...",
        status="",
    )
    r.handle = handle
    r.template = template
    r.format_key = "carousel"
    r.draftable = True
    return r


def test_three_carousels_all_get_primary_template():
    d = date(2026, 5, 12)
    rows = [_row(d), _row(d), _row(d)]
    _assign_carousel_slot_templates(rows)
    assert [r.template for r in rows] == ["carousel"] * 3
    assert [r.skip_reason for r in rows] == [""] * 3


def test_fourth_carousel_gets_overflow_template():
    d = date(2026, 5, 12)
    rows = [_row(d) for _ in range(4)]
    _assign_carousel_slot_templates(rows)
    assert [r.template for r in rows] == [
        "carousel",
        "carousel",
        "carousel",
        "carousel_overflow",
    ]
    assert all(r.skip_reason == "" for r in rows)


def test_fifth_carousel_is_skipped():
    d = date(2026, 5, 12)
    rows = [_row(d) for _ in range(5)]
    _assign_carousel_slot_templates(rows)
    assert rows[4].skip_reason.startswith("more than 4 carousels/day")
    # First four keep their template assignments.
    assert rows[0].template == "carousel"
    assert rows[3].template == "carousel_overflow"


def test_ignores_non_carousel_rows():
    d = date(2026, 5, 12)
    reel = _row(d, template="pull_quote")
    reel.format_key = "reel"
    carousels = [_row(d) for _ in range(2)]
    rows = [reel, *carousels]
    _assign_carousel_slot_templates(rows)
    assert reel.template == "pull_quote"  # untouched
    assert all(r.template == "carousel" for r in carousels)


def test_ignores_other_handles():
    d = date(2026, 5, 12)
    li = _row(d, handle="linkedin_brand")
    ig = [_row(d) for _ in range(4)]
    rows = [li, *ig]
    _assign_carousel_slot_templates(rows)
    assert li.template == "carousel"  # untouched (different handle)
    assert ig[3].template == "carousel_overflow"


def test_groups_by_date_independently():
    d1 = date(2026, 5, 12)
    d2 = date(2026, 5, 13)
    day1 = [_row(d1) for _ in range(4)]
    day2 = [_row(d2) for _ in range(3)]
    rows = [*day1, *day2]
    _assign_carousel_slot_templates(rows)
    assert day1[3].template == "carousel_overflow"
    assert [r.template for r in day2] == ["carousel"] * 3


def test_parse_calendar_resolves_three_distinct_slots(tmp_path):
    """End-to-end: a calendar with 3 carousels on one day resolves to
    09:00, 13:00, 19:00 via the playbook slots block."""
    from content_factory.planning.calendar_parser import parse_calendar

    md = tmp_path / "cal.md"
    md.write_text(
        "# 2026-05-12 -> 2026-05-13\n\n"
        "| Date | Channel | Handle | Format | Content | Status |\n"
        "|------|---------|--------|--------|---------|--------|\n"
        "| Tue May 12 | Instagram | @instagram | carousel | A | Ready |\n"
        "| Tue May 12 | Instagram | @instagram | carousel | B | Ready |\n"
        "| Tue May 12 | Instagram | @instagram | carousel | C | Ready |\n"
    )
    rows = parse_calendar(md)
    times = sorted(
        r.slot_time.strftime("%H:%M") for r in rows if r.slot_time
    )
    assert times == ["09:00", "13:00", "19:00"]


def test_parse_calendar_fourth_carousel_lands_at_21_00(tmp_path):
    from content_factory.planning.calendar_parser import parse_calendar

    md = tmp_path / "cal.md"
    md.write_text(
        "# 2026-05-12 -> 2026-05-13\n\n"
        "| Date | Channel | Handle | Format | Content | Status |\n"
        "|------|---------|--------|--------|---------|--------|\n"
        "| Tue May 12 | Instagram | @instagram | carousel | A | Ready |\n"
        "| Tue May 12 | Instagram | @instagram | carousel | B | Ready |\n"
        "| Tue May 12 | Instagram | @instagram | carousel | C | Ready |\n"
        "| Tue May 12 | Instagram | @instagram | carousel | D | Ready |\n"
    )
    rows = parse_calendar(md)
    times = sorted(
        r.slot_time.strftime("%H:%M") for r in rows if r.slot_time
    )
    assert times == ["09:00", "13:00", "19:00", "21:00"]
