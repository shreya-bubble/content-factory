# src/content_factory/calendar_director/reel_spec_writer.py
"""Writes per-day reel JSON specs for the existing reel autobuild orchestrator."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from content_factory.calendar_director.types import DayPlan, ReelSlotPlan

log = logging.getLogger(__name__)


def _reel_to_dict(r: ReelSlotPlan, day_number: int, week_start_iso: str) -> dict:
    return {
        "slot_label": r.slot_label,
        "ist_time_of_day": r.ist_time_of_day,
        "pillar": r.pillar,
        "reel_id": r.reel_id,
        "day_number": day_number,
        "cta_keyword": r.cta_keyword,
        "presenter_look_id": r.presenter_look_id,
        "wardrobe_description": "",
        "scene_description": "",
        "setup_description": "",
        "script": "",
        "punch_words": [],
        "share_line": "",
        "save_line": "",
        "is_reference_style": r.is_reference_style,
        "b_rolls": [],
        "week_start_iso": week_start_iso,
        "headline": r.headline,
        "angle": r.angle,
        "is_trend": r.is_trend,
        "trend_source_url": r.trend_source_url,
    }


def write_specs(plan: DayPlan, *, specs_dir: Path) -> Path:
    specs_dir.mkdir(parents=True, exist_ok=True)
    target = specs_dir / f"{plan.target_date.isoformat()}.json"
    if target.exists():
        log.info("spec exists for %s, skipping overwrite", plan.target_date)
        return target

    week_start = plan.target_date.fromordinal(
        plan.target_date.toordinal() - plan.target_date.weekday()
    ).isoformat()

    reels = []
    day_number = (plan.target_date - plan.target_date.replace(month=1, day=1)).days + 900
    if plan.reel_trend:
        reels.append(_reel_to_dict(plan.reel_trend, day_number, week_start))
    reels.append(_reel_to_dict(plan.reel_evergreen, day_number, week_start))

    payload = {"target_date": plan.target_date.isoformat(), "reels": reels, "week_start_iso": week_start}
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(target)
    return target
