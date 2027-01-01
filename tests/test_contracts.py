"""Round-trip + validation tests for the v2 reels-engine contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from content_factory.reels_engine.lane_a.contracts import (
    Beat,
    BeatGrade,
    Critique,
    ReferenceGap,
    RetryDirective,
    Shot,
    TimedAudio,
    TranscribedWordRef,
)


FIXTURE = Path(__file__).parent / "fixtures" / "contracts_sample.json"


def test_beat_round_trip():
    b = Beat(
        id="b01",
        text="Hello world",
        role="presenter",
        emphasis="high",
        shot_intent="fast hook",
        target_seconds=3.0,
    )
    restored = Beat.from_dict(b.to_dict())
    assert restored == b


def test_beat_rejects_bad_role():
    with pytest.raises(ValueError):
        Beat(id="b01", text="x", role="unknown_kind",
             emphasis="mid", shot_intent="x", target_seconds=1.0)


def test_beat_rejects_bad_emphasis():
    with pytest.raises(ValueError):
        Beat(id="b01", text="x", role="presenter",
             emphasis="intense", shot_intent="x", target_seconds=1.0)


def test_timed_audio_round_trip(tmp_path: Path):
    wav = tmp_path / "audio.wav"
    wav.write_bytes(b"RIFF")  # contents don't matter; existence does
    ta = TimedAudio(
        wav_path=wav,
        total_duration_s=22.5,
        beat_windows={"b01": (0.0, 5.0), "b02": (5.1, 22.5)},
        word_timestamps=[
            TranscribedWordRef(text="Hello", start_s=0.0, end_s=0.4),
            TranscribedWordRef(text="world", start_s=0.5, end_s=0.9),
        ],
    )
    d = ta.to_dict()
    restored = TimedAudio.from_dict(d)
    assert restored == ta


def test_shot_round_trip():
    s = Shot(
        beat_id="b01",
        kind="presenter",
        start_s=0.0,
        end_s=6.0,
        params={"hedra_keyframe": "assets/presenter_v1.png"},
    )
    restored = Shot.from_dict(s.to_dict())
    assert restored == s


def test_critique_round_trip():
    c = Critique(
        overall_grade="tune",
        per_beat={
            "b01": BeatGrade(
                beat_id="b01",
                grade="ship",
                reason="hook lands",
                suggested_fix="",
                attributed_skill="beat_writer",
            ),
            "b02": BeatGrade(
                beat_id="b02",
                grade="tune",
                reason="typography readable but stretched",
                suggested_fix="shrink FITTED_SIZE by 4px",
                attributed_skill="compositor",
            ),
        },
        deterministic_checks={"subtitle_overflow": False, "audio_rms_ok": True},
        reference_gap=ReferenceGap(score=0.7, top_gaps=["hook energy"]),
        retry_directives=[
            RetryDirective(beat_id="b02", skill="compositor",
                           params={"fitted_size_delta_px": -4}),
        ],
    )
    restored = Critique.from_dict(c.to_dict())
    assert restored == c


def test_critique_loads_from_sample_fixture():
    data = json.loads(FIXTURE.read_text())
    c = Critique.from_dict(data)
    assert c.overall_grade in {"ship", "tune", "reshoot"}
    assert len(c.per_beat) >= 1


from content_factory.reels_engine.lane_a.brief import ReelBrief, Keyframe


def test_brief_reel_id_shape(tmp_path: Path):
    anchor = tmp_path / "anchor.png"
    anchor.write_bytes(b"\x89PNG")
    brief = ReelBrief(
        day_number=1,
        date="2026-05-10",
        character_anchor_images=[anchor],
        setup_description="...",
        keyframes=[Keyframe(prompt="p", duration_s=20.0)],
        script_text="Hello world.",
        output_dir=tmp_path,
    )
    assert brief.reel_id == "day001"
    assert brief.artifact_dir == tmp_path / "2026-05-10" / "day001"
