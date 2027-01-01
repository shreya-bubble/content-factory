"""Unit tests for Tier-1 (deterministic, no-LLM) critic checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from content_factory.reels_engine.lane_a import critic
from content_factory.reels_engine.lane_a.contracts import (
    Beat, Shot, TimedAudio, TranscribedWordRef,
)
from content_factory.reels_engine.lane_a.critic import (
    _audio_rms_ok,
    check_duration_drift,
    check_shot_boundary_alignment,
    check_subtitle_overflow,
    check_watchlist_pronunciation,
    run_tier1,
)
from content_factory.reels_engine.lane_a.subtitles import SubtitleCue


def _ta(total: float = 20.0, windows=None) -> TimedAudio:
    return TimedAudio(
        wav_path=Path("/tmp/fake.wav"),
        total_duration_s=total,
        beat_windows=windows or {"b01": (0.0, total)},
        word_timestamps=[],
    )


def test_check_subtitle_overflow_passes_when_all_within_budget():
    cues = [
        SubtitleCue(text="HELLO WORLD", start_s=0.0, end_s=1.0),
        SubtitleCue(text="ANOTHER SHORT LINE", start_s=1.0, end_s=2.0),
    ]
    assert check_subtitle_overflow(cues) is True


def test_check_subtitle_overflow_fails_on_wide_clinical_term():
    # 15 uppercase letters of DM Sans at fontsize 76 almost certainly fits
    # 1000px. A pathological line of 90 chars won't.
    too_wide = "INNOSSITOLINNOSSITOLINNOSSITOLINNOSSITOLINNOSSITOLINNOSSITOLINNOSSITOLINNOSSITOLINNOSSITOL"
    cues = [SubtitleCue(text=too_wide, start_s=0.0, end_s=1.0)]
    assert check_subtitle_overflow(cues) is False


def test_check_duration_drift_ok_within_15_percent():
    beats = [
        Beat(id="b01", text="x", role="presenter", emphasis="high",
             shot_intent="hook", target_seconds=5.0),
        Beat(id="b02", text="y", role="presenter", emphasis="mid",
             shot_intent="cta", target_seconds=5.0),
    ]
    # Actual duration 11s vs planned 10s = 10% drift = PASS
    assert check_duration_drift(beats, actual_duration_s=11.0) is True


def test_check_duration_drift_fails_past_15_percent():
    beats = [Beat(id="b01", text="x", role="presenter", emphasis="high",
                  shot_intent="hook", target_seconds=10.0)]
    # 13s vs 10s planned = 30% drift = FAIL
    assert check_duration_drift(beats, actual_duration_s=13.0) is False


def test_check_shot_boundary_alignment_passes_on_contiguous_shots():
    shots = [
        Shot(beat_id="b01", kind="presenter", start_s=0.0, end_s=5.0, params={}),
        Shot(beat_id="b02", kind="presenter", start_s=5.0, end_s=10.0, params={}),
    ]
    ta = _ta(total=10.0, windows={"b01": (0.0, 5.0), "b02": (5.0, 10.0)})
    assert check_shot_boundary_alignment(shots, ta) is True


def test_check_shot_boundary_alignment_fails_on_gap():
    # 0.3s gap between shots — >100ms cutoff
    shots = [
        Shot(beat_id="b01", kind="presenter", start_s=0.0, end_s=5.0, params={}),
        Shot(beat_id="b01", kind="presenter", start_s=5.3, end_s=10.0, params={}),
    ]
    ta = _ta(total=10.0)
    assert check_shot_boundary_alignment(shots, ta) is False


def _write_wav(path: Path, samples: list[int], rate: int = 22050) -> None:
    import struct
    import wave
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def test_audio_rms_ok_flags_mid_beat_dead_air(tmp_path: Path):
    rate = 22050
    # 2s loud + 1s silence + 2s loud.  Silence is mid-beat and >= 700ms.
    loud = [8000] * (2 * rate)
    silence = [0] * rate
    samples = loud + silence + loud
    wav = tmp_path / "dead.wav"
    _write_wav(wav, samples, rate)
    # One long beat covering the full WAV — no known join near the silence.
    windows = {"b01": (0.0, 5.0)}
    assert _audio_rms_ok(wav, windows) is False


def test_audio_rms_ok_excuses_silence_at_beat_join(tmp_path: Path):
    rate = 22050
    # 2s loud + 1s silence + 2s loud. Silence lives at a declared beat join.
    loud = [8000] * (2 * rate)
    silence = [0] * rate
    samples = loud + silence + loud
    wav = tmp_path / "join.wav"
    _write_wav(wav, samples, rate)
    # Beat b01 ends at 2.5s (middle of the silent stretch). Join tolerance
    # should let the silence slide.
    windows = {"b01": (0.0, 2.5), "b02": (2.5, 5.0)}
    assert _audio_rms_ok(wav, windows) is True


def test_audio_rms_ok_passes_short_silence(tmp_path: Path):
    rate = 22050
    # 400ms silence — under the 700ms window, never fails.
    loud = [8000] * (2 * rate)
    silence = [0] * int(rate * 0.4)
    samples = loud + silence + loud
    wav = tmp_path / "short.wav"
    _write_wav(wav, samples, rate)
    assert _audio_rms_ok(wav, {"b01": (0.0, 5.0)}) is True


@pytest.fixture
def listed_word(monkeypatch):
    monkeypatch.setattr(critic, "_RESPELL", {"Sourdough": "sowerdoe"})


def test_check_watchlist_pronunciation_passes_when_all_present(listed_word):
    # Script has "sourdough"; transcript also has it (or a tolerable variant).
    script = "Sourdough works as well."
    transcript_text = "sourdough works as well"
    assert check_watchlist_pronunciation(script, transcript_text) is True


def test_check_watchlist_pronunciation_fails_when_term_missing(listed_word):
    script = "Sourdough works as well."
    transcript_text = "sordid works as well"  # mangled
    assert check_watchlist_pronunciation(script, transcript_text) is False


def test_run_tier1_aggregates_checks(tmp_path: Path, listed_word):
    # Happy-path sanity: no gap, no drift, no wide subtitle, term present.
    beats = [Beat(id="b01", text="Sourdough works.", role="presenter",
                  emphasis="high", shot_intent="hook", target_seconds=5.0)]
    ta = _ta(total=5.0)
    shots = [Shot(beat_id="b01", kind="presenter", start_s=0.0, end_s=5.0, params={})]
    cues = [SubtitleCue(text="SOURDOUGH WORKS", start_s=0.0, end_s=2.0)]
    mp4 = tmp_path / "final.mp4"
    mp4.write_bytes(b"\x00\x00\x00\x20ftyp")  # fake container — passes existence

    checks = run_tier1(
        final_mp4=mp4, beats=beats, timed_audio=ta, shots=shots,
        subtitle_cues=cues, transcript_text="sourdough works",
    )
    assert checks["subtitle_ok"] is True
    assert checks["duration_drift_ok"] is True
    assert checks["shot_boundary_alignment_ok"] is True
    assert checks["watchlist_pronunciation_ok"] is True


from content_factory.reels_engine.lane_a.contracts import (
    BeatGrade, Critique, ReferenceGap,
)
from content_factory.reels_engine.lane_a.critic import (
    derive_overall_grade,
    derive_retry_directives,
)


def _bg(beat_id: str, grade: str, skill: str = "compositor") -> BeatGrade:
    return BeatGrade(
        beat_id=beat_id, grade=grade, reason="x",
        suggested_fix="y", attributed_skill=skill,
    )


def test_derive_overall_grade_reshoot_on_tier1_fail():
    checks = {"subtitle_ok": False}  # any *_ok == False is a failure
    grade = derive_overall_grade(
        checks=checks,
        per_beat={"b01": _bg("b01", "ship")},
        reference_gap=None,
    )
    assert grade == "reshoot"


def test_derive_overall_grade_reshoot_on_two_plus_reshoot_beats():
    grade = derive_overall_grade(
        checks={"subtitle_ok": True},
        per_beat={
            "b01": _bg("b01", "reshoot"),
            "b02": _bg("b02", "reshoot"),
            "b03": _bg("b03", "ship"),
        },
        reference_gap=None,
    )
    assert grade == "reshoot"


def test_derive_overall_grade_tune_on_any_tune():
    grade = derive_overall_grade(
        checks={"subtitle_ok": True},
        per_beat={
            "b01": _bg("b01", "ship"),
            "b02": _bg("b02", "tune"),
        },
        reference_gap=None,
    )
    assert grade == "tune"


def test_derive_overall_grade_ship_on_all_clean():
    grade = derive_overall_grade(
        checks={"subtitle_ok": True, "audio_rms_ok": True},
        per_beat={
            "b01": _bg("b01", "ship"),
            "b02": _bg("b02", "ship"),
        },
        reference_gap=ReferenceGap(score=0.9, top_gaps=[]),
    )
    assert grade == "ship"


def test_derive_retry_directives_one_per_nonship_beat():
    per_beat = {
        "b01": _bg("b01", "ship", "beat_writer"),
        "b02": _bg("b02", "tune", "compositor"),
        "b03": _bg("b03", "reshoot", "voice_director"),
    }
    directives = derive_retry_directives(per_beat)
    assert {d.beat_id for d in directives} == {"b02", "b03"}
    assert {d.skill for d in directives} == {"compositor", "voice_director"}


def test_derive_retry_directives_skips_unknown_skill():
    per_beat = {"b01": _bg("b01", "tune", "unknown")}
    directives = derive_retry_directives(per_beat)
    # Unknown skill can't be retried; skip.
    assert directives == []
