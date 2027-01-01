# tests/calendar_director/test_reel_spec_writer.py
import json
from datetime import date

from content_factory.calendar_director.reel_spec_writer import write_specs
from content_factory.calendar_director.types import (
    DayPlan, LinkedinDrop, ReelSlotPlan, CarouselSlotPlan,
)


def _plan(d):
    return DayPlan(
        target_date=d,
        reel_trend=ReelSlotPlan(
            slot_label="sun_09", ist_time_of_day="09:00", pillar="trend",
            reel_id="trend_2026-05-25_levain_presenter", cta_keyword="levain",
            presenter_look_id="L3", headline="levain rename", angle="Indian-angle",
            is_trend=True, trend_source_url="https://example.com",
            is_reference_style=False,
        ),
        reel_evergreen=ReelSlotPlan(
            slot_label="sun_16", ist_time_of_day="16:00", pillar="fitness",
            reel_id="evergreen_2026-05-25_strength_presenter", cta_keyword="HOME",
            presenter_look_id="L11", headline="20-minute strength routine",
            angle="", is_trend=False, trend_source_url=None,
            is_reference_style=False,
        ),
        carousel_trend=CarouselSlotPlan(
            slot_label="0930", ist_time_of_day="09:30", style="porcelain",
            headline="x", angle="", is_trend=True, trend_source_url=None,
        ),
        carousel_evergreen=CarouselSlotPlan(
            slot_label="1530", ist_time_of_day="15:30", style="watercolor",
            headline="y", angle="", is_trend=False, trend_source_url=None,
        ),
        linkedin=LinkedinDrop(author="personal", topic_seed="levain rename", is_trend=True),
    )


def test_writes_two_reels_to_spec_file(tmp_path):
    plan = _plan(date(2026, 5, 25))
    out = write_specs(plan, specs_dir=tmp_path)
    data = json.loads(out.read_text())
    assert data["target_date"] == "2026-05-25"
    assert len(data["reels"]) == 2
    slots = {r["slot_label"] for r in data["reels"]}
    assert slots == {"sun_09", "sun_16"}


def test_skips_when_spec_already_exists(tmp_path):
    plan = _plan(date(2026, 5, 25))
    target = tmp_path / "2026-05-25.json"
    target.write_text('{"locked": true}')
    out = write_specs(plan, specs_dir=tmp_path)
    assert out.read_text() == '{"locked": true}'
