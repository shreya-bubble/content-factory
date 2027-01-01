"""Tests for the Tier-2 prompt builder and response parser.

Actual Gemini calls are not exercised here — the upload-and-prompt flow
is integration-tested at Task 8.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from content_factory.reels_engine.lane_a.contracts import (
    Beat, ReferenceGap, Shot, TimedAudio,
)
from content_factory.reels_engine.lane_a.critic import (
    build_tier2_prompt,
    build_tier3_prompt,
    parse_tier2_response,
    parse_tier3_response,
)


FIXTURE_DIR = Path(__file__).parent / "fixtures"


def _beat(beat_id: str = "b01") -> Beat:
    return Beat(
        id=beat_id, text="Sourdough works as well.", role="typography",
        emphasis="mid", shot_intent="beat 2", target_seconds=5.0,
    )


def _ta() -> TimedAudio:
    return TimedAudio(
        wav_path=Path("/tmp/fake.wav"), total_duration_s=20.0,
        beat_windows={"b01": (0.0, 5.0), "b02": (5.0, 10.0)},
        word_timestamps=[],
    )


def _shots() -> list[Shot]:
    return [
        Shot(beat_id="b01", kind="typography", start_s=0.0, end_s=5.0,
             params={"lines": ["WHAT THEY", "DON'T TELL YOU"]}),
        Shot(beat_id="b02", kind="presenter", start_s=5.0, end_s=10.0, params={}),
    ]


def test_build_tier2_prompt_mentions_beat_window_and_role():
    prompt = build_tier2_prompt(beat=_beat("b01"), timed_audio=_ta(), shots=_shots())
    assert "b01" in prompt
    assert "0.0" in prompt and "5.0" in prompt      # window
    assert "typography" in prompt.lower()           # role
    assert "Sourdough works as well" in prompt       # beat text


def test_build_tier2_prompt_lists_shot_kinds_for_beat():
    prompt = build_tier2_prompt(beat=_beat("b01"), timed_audio=_ta(), shots=_shots())
    assert "typography" in prompt
    # Only the beat's own shots should appear
    assert prompt.count("0.0-5.0") >= 1 or "0.00-5.00" in prompt


def test_parse_tier2_response_happy_path():
    raw = json.loads((FIXTURE_DIR / "critic_tier2_response_sample.json").read_text())
    grade = parse_tier2_response(beat_id="b01", payload=raw)
    assert grade.beat_id == "b01"
    assert grade.grade == "tune"
    assert "DON'T TELL YOU" in grade.reason
    assert grade.attributed_skill == "compositor"


def test_parse_tier2_response_rejects_unknown_skill():
    bad = {"grade": "tune", "reason": "x", "suggested_fix": "y",
           "attributed_skill": "banana_designer"}
    with pytest.raises(ValueError):
        parse_tier2_response(beat_id="b01", payload=bad)


def test_parse_tier2_response_coerces_missing_fields_to_defaults():
    minimal = {"grade": "ship"}
    grade = parse_tier2_response(beat_id="b01", payload=minimal)
    assert grade.grade == "ship"
    assert grade.reason == ""
    assert grade.suggested_fix == ""
    assert grade.attributed_skill == "unknown"


def test_parse_tier3_happy_path():
    raw = json.loads((FIXTURE_DIR / "critic_tier3_response_sample.json").read_text())
    gap = parse_tier3_response(raw)
    assert isinstance(gap, ReferenceGap)
    assert 0.0 <= gap.score <= 1.0
    assert len(gap.top_gaps) == 3


def test_parse_tier3_clamps_score_to_unit_interval():
    gap = parse_tier3_response({"score": 1.8, "top_gaps": []})
    assert gap.score == 1.0
    gap = parse_tier3_response({"score": -0.5, "top_gaps": []})
    assert gap.score == 0.0


def test_build_tier3_prompt_mentions_reference():
    prompt = build_tier3_prompt(reference_label="Vox explainer — sleep study")
    assert "Vox explainer" in prompt
    assert "hook energy" in prompt.lower()
