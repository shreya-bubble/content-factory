"""Tests for beat_writer -- parsing, validation, retry loop.

The LLM call is monkey-patched so the tests run offline.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from content_factory.reels_engine.lane_a import beat_writer
from content_factory.reels_engine.lane_a.beat_writer import (
    BeatWriterError,
    _parse,
    _validate,
    write,
)
from content_factory.reels_engine.lane_a.brief import ReelBrief


def _good_beats_json() -> str:
    return json.dumps([
        {"id": "b01", "text": "Everyone has heard two words.", "role": "typography",
         "emphasis": "high", "shot_intent": "fast hook", "target_seconds": 2.5},
        {"id": "b02", "text": "Sourdough works just as well.", "role": "typography",
         "emphasis": "mid", "shot_intent": "reveal", "target_seconds": 3.5},
        {"id": "b03", "text": "Sixty percent of people agreed.", "role": "stills",
         "emphasis": "high", "shot_intent": "stat reveal", "target_seconds": 4.0},
        {"id": "b04", "text": "It is cheap and over the counter.", "role": "broll",
         "emphasis": "mid", "shot_intent": "cynical beat", "target_seconds": 4.0},
        {"id": "b05", "text": "Comment HELLO for the trials.", "role": "presenter",
         "emphasis": "mid", "shot_intent": "cta", "target_seconds": 5.0},
    ])


def _brief(tmp_path: Path) -> ReelBrief:
    from content_factory.reels_engine.lane_a.brief import Keyframe
    return ReelBrief(
        day_number=5,
        date="2026-05-10",
        character_anchor_images=[tmp_path / "img.png"],
        setup_description="warm kitchen",
        keyframes=[Keyframe(prompt="face-on", duration_s=5.0)],
        script_text="Sourdough works for better bread.",
        voice_direction="warm, mid-paced",
        output_dir=tmp_path,
    )


def test_parse_plain_json_array():
    beats = _parse(_good_beats_json())
    assert len(beats) == 5
    assert beats[0].id == "b01"


def test_parse_tolerates_code_fence():
    text = "Here you go:\n\n```json\n" + _good_beats_json() + "\n```\n"
    beats = _parse(text)
    assert len(beats) == 5


def test_parse_rejects_no_json():
    with pytest.raises(BeatWriterError, match="no JSON array"):
        _parse("I cannot help with that.")


def test_parse_rejects_non_array():
    with pytest.raises(BeatWriterError, match="no JSON array"):
        _parse('{"beats": []}')


def test_validate_accepts_happy_path():
    beats = _parse(_good_beats_json())
    _validate(beats)  # no raise


def test_validate_rejects_too_few_beats():
    payload = json.loads(_good_beats_json())[:2]
    with pytest.raises(BeatWriterError, match="4-6 beats"):
        _validate(_parse(json.dumps(payload)))


def test_validate_rejects_total_over_35s():
    payload = json.loads(_good_beats_json())
    payload[-1]["target_seconds"] = 25.0  # push total over 35
    with pytest.raises(BeatWriterError, match="total target_seconds"):
        _validate(_parse(json.dumps(payload)))


def test_validate_rejects_too_much_presenter():
    payload = json.loads(_good_beats_json())
    for p in payload:
        p["role"] = "presenter"
        p["target_seconds"] = min(p["target_seconds"], 7.0)
    with pytest.raises(BeatWriterError, match="non-presenter"):
        _validate(_parse(json.dumps(payload)))


def test_validate_rejects_first_beat_not_high_emphasis():
    payload = json.loads(_good_beats_json())
    payload[0]["emphasis"] = "mid"
    with pytest.raises(BeatWriterError, match="first beat must have emphasis=high"):
        _validate(_parse(json.dumps(payload)))


def test_validate_rejects_first_beat_too_long():
    payload = json.loads(_good_beats_json())
    payload[0]["target_seconds"] = 5.0
    with pytest.raises(BeatWriterError, match="first beat target_seconds"):
        _validate(_parse(json.dumps(payload)))


def test_validate_rejects_multi_sentence_beat_over_6s():
    # Non-presenter beat over 6s still fails because EL sentence-boundary
    # silences in a longer beat trip audio_rms_ok.
    payload = json.loads(_good_beats_json())
    payload[2]["target_seconds"] = 7.0  # was 4.0; total also rises but stays <=35
    payload[-1]["target_seconds"] = 2.0  # bring total back under 35
    with pytest.raises(BeatWriterError, match="6.0s ceiling"):
        _validate(_parse(json.dumps(payload)))


def test_validate_rejects_long_presenter_beat():
    payload = json.loads(_good_beats_json())
    payload[-1]["role"] = "presenter"
    payload[-1]["target_seconds"] = 10.0  # > 8s
    with pytest.raises(BeatWriterError, match="presenter target_seconds"):
        _validate(_parse(json.dumps(payload)))


def test_validate_rejects_square_bracket_marker():
    payload = json.loads(_good_beats_json())
    payload[2]["text"] = "[B-ROLL] generic insert"
    with pytest.raises(BeatWriterError, match="contains markers"):
        _validate(_parse(json.dumps(payload)))


def test_write_succeeds_on_first_try(monkeypatch, tmp_path):
    calls = []

    def fake_call(**kwargs):
        calls.append(kwargs)
        return _good_beats_json()

    monkeypatch.setattr(beat_writer, "call_messages", fake_call)
    beats = write(_brief(tmp_path))
    assert len(beats) == 5
    assert len(calls) == 1


def test_write_retries_on_schema_miss(monkeypatch, tmp_path):
    """First attempt returns a short array; second returns valid output."""
    calls = []
    responses = [
        json.dumps([{"id": "b01", "text": "too short", "role": "presenter",
                     "emphasis": "high", "shot_intent": "x",
                     "target_seconds": 2.0}]),  # only 1 beat -> retry
        _good_beats_json(),
    ]

    def fake_call(**kwargs):
        calls.append(kwargs)
        return responses[len(calls) - 1]

    monkeypatch.setattr(beat_writer, "call_messages", fake_call)
    beats = write(_brief(tmp_path))
    assert len(beats) == 5
    assert len(calls) == 2
    # Retry prompt must include the previous violation.
    assert "Previous attempt failed" in calls[1]["messages"][0]["content"]


def test_write_respects_allowed_roles(monkeypatch, tmp_path):
    """Beat with role outside allowed_roles must trigger a retry."""
    bad_then_good = [
        # First attempt has role="presenter" which isn't allowed.
        json.dumps([
            {"id": "b01", "text": "Hook.", "role": "presenter",
             "emphasis": "high", "shot_intent": "hook", "target_seconds": 2.0},
            {"id": "b02", "text": "Body.", "role": "typography",
             "emphasis": "mid", "shot_intent": "reveal", "target_seconds": 3.0},
            {"id": "b03", "text": "Stat.", "role": "typography",
             "emphasis": "high", "shot_intent": "stat", "target_seconds": 3.0},
            {"id": "b04", "text": "Cta.", "role": "typography",
             "emphasis": "mid", "shot_intent": "cta", "target_seconds": 3.0},
        ]),
        _good_beats_json().replace('"role": "presenter"', '"role": "typography"'),
    ]
    calls = []

    def fake_call(**kwargs):
        calls.append(kwargs)
        return bad_then_good[len(calls) - 1]

    monkeypatch.setattr(beat_writer, "call_messages", fake_call)
    beats = write(
        _brief(tmp_path),
        allowed_roles=["typography", "stills", "broll"],
    )
    assert all(b.role != "presenter" for b in beats)
    assert len(calls) == 2
    # The prompt must have surfaced the restriction.
    assert "Role restriction" in calls[0]["messages"][0]["content"]


def test_write_rejects_empty_allowed_roles(tmp_path):
    with pytest.raises(ValueError, match="cannot be empty"):
        write(_brief(tmp_path), allowed_roles=[])


def test_write_rejects_invalid_allowed_roles(tmp_path):
    with pytest.raises(ValueError, match="invalid roles"):
        write(_brief(tmp_path), allowed_roles=["typography", "bogus"])


def test_write_raises_after_retry_budget(monkeypatch, tmp_path):
    def fake_call(**kwargs):
        return "I cannot help."

    monkeypatch.setattr(beat_writer, "call_messages", fake_call)
    with pytest.raises(BeatWriterError, match="exhausted retries"):
        write(_brief(tmp_path))
