"""Tests for shot_planner.plan -- Beat[] + TimedAudio -> Shot[]."""

from __future__ import annotations

from pathlib import Path

import pytest

from content_factory.reels_engine.lane_a.contracts import Beat, TimedAudio
from content_factory.reels_engine.lane_a.shot_planner import (
    ShotPlannerInputs,
    plan,
)


def _ta(windows: dict) -> TimedAudio:
    total = max(e for _, e in windows.values())
    return TimedAudio(
        wav_path=Path("/tmp/fake.wav"), total_duration_s=total,
        beat_windows=windows, word_timestamps=[],
    )


def _beat(
    bid: str, text: str, role: str = "typography",
    emphasis: str = "mid", shot_intent: str = "reveal", dur: float = 3.0,
) -> Beat:
    return Beat(id=bid, text=text, role=role, emphasis=emphasis,
                shot_intent=shot_intent, target_seconds=dur)


def test_plan_emits_one_shot_per_beat():
    beats = [
        _beat("b01", "Everyone with sourdough has heard lose weight.", "presenter", "high"),
        _beat("b02", "Sourdough works just as well.", "typography", "mid"),
        _beat("b03", "Comment HELLO for the trials.", "stills", "mid"),
    ]
    ta = _ta({"b01": (0.0, 4.0), "b02": (4.0, 7.0), "b03": (7.0, 10.0)})
    shots = plan(beats, ta)
    assert [s.beat_id for s in shots] == ["b01", "b02", "b03"]
    assert [s.kind for s in shots] == ["presenter", "typography", "stills"]


def test_plan_presenter_high_emphasis_gets_zoom_punch():
    beats = [_beat("b01", "Everyone has heard this.", "presenter", "high", dur=4.0)]
    ta = _ta({"b01": (0.0, 4.0)})
    shots = plan(beats, ta)
    assert shots[0].params["zoom"] == pytest.approx(1.12)


def test_plan_presenter_mid_emphasis_no_zoom():
    beats = [_beat("b01", "We read the trials.", "presenter", "mid", dur=4.0)]
    ta = _ta({"b01": (0.0, 4.0)})
    shots = plan(beats, ta)
    assert shots[0].params["zoom"] == pytest.approx(1.0)


def test_plan_presenter_hedra_mp4_threads_through():
    beats = [_beat("b01", "Hook.", "presenter", "high", dur=3.0)]
    ta = _ta({"b01": (0.0, 3.0)})
    hedra = Path("/tmp/hedra.mp4")
    shots = plan(beats, ta, inputs=ShotPlannerInputs(hedra_mp4=hedra))
    assert shots[0].params["hedra_mp4"] == str(hedra)


def test_plan_typography_extracts_uppercase_lines():
    beats = [_beat("b01", "But here's what they don't tell you. Sourdough works.",
                   role="typography", emphasis="high", dur=3.0)]
    ta = _ta({"b01": (0.0, 3.0)})
    shots = plan(beats, ta)
    lines = shots[0].params["lines"]
    assert isinstance(lines, list) and 1 <= len(lines) <= 3
    # All line texts must be uppercase and non-empty.
    for line in lines:
        assert line["text"] == line["text"].upper() != ""
    # Last line gets the accent since emphasis=high.
    assert lines[-1].get("accent") is True


def test_plan_typography_low_emphasis_no_accent_rule():
    beats = [_beat("b01", "Quiet CTA line.", "typography", "low", dur=2.0)]
    ta = _ta({"b01": (0.0, 2.0)})
    shots = plan(beats, ta)
    assert shots[0].params["accent_rule"] is False


def test_plan_broll_emits_nova_prompt_under_limit():
    beats = [_beat("b01", "Warm Indian morning kitchen scene.", "broll",
                   "mid", shot_intent="establishing wide")]
    ta = _ta({"b01": (0.0, 3.0)})
    shots = plan(beats, ta)
    prompt = shots[0].params["nova_prompt"]
    assert isinstance(prompt, str) and len(prompt) <= 512
    assert "establishing wide" in prompt


def test_plan_stills_direction_follows_emphasis():
    beats = [
        _beat("b01", "Hook.", "stills", "high"),
        _beat("b02", "Middle.", "stills", "mid"),
        _beat("b03", "Tail.", "stills", "low"),
    ]
    ta = _ta({"b01": (0.0, 2.0), "b02": (2.0, 4.0), "b03": (4.0, 6.0)})
    shots = plan(beats, ta)
    assert shots[0].params["direction"] == "in"
    assert shots[1].params["direction"] == "up"
    assert shots[2].params["direction"] == "out"


def test_plan_rejects_missing_beat_window():
    beats = [_beat("b01", "A beat.", "typography")]
    ta = _ta({"b02": (0.0, 3.0)})
    with pytest.raises(ValueError, match="missing window"):
        plan(beats, ta)


def test_plan_rejects_nonpositive_window():
    beats = [_beat("b01", "Flat.", "typography")]
    ta = TimedAudio(
        wav_path=Path("/tmp/fake.wav"), total_duration_s=5.0,
        beat_windows={"b01": (3.0, 3.0)},
    )
    with pytest.raises(ValueError, match="non-positive window"):
        plan(beats, ta)


def test_plan_mixed_role_falls_back_to_typography():
    beats = [_beat("b01", "Layered.", "mixed", "mid")]
    ta = _ta({"b01": (0.0, 3.0)})
    shots = plan(beats, ta)
    # Fallback: kind downgrades to typography so compose_shots can dispatch.
    assert shots[0].kind == "typography"
    assert "lines" in shots[0].params
