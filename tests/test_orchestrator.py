"""Tests for the v2 orchestrator -- wiring + retry loop.

External calls (Claude, ElevenLabs, Hedra, ffmpeg, Gemini Slack) are
monkey-patched; the orchestrator is driven end-to-end with in-memory
stand-ins so the test suite stays offline + fast.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from content_factory.reels_engine.lane_a import orchestrator
from content_factory.reels_engine.lane_a.brief import Keyframe, ReelBrief
from content_factory.reels_engine.lane_a.contracts import (
    Beat, BeatGrade, Critique, Shot, TimedAudio,
)


def _brief(tmp_path: Path) -> ReelBrief:
    anchor = tmp_path / "anchor.png"
    anchor.write_bytes(b"\x89PNG\r\n\x1a\n\x00fake")
    return ReelBrief(
        day_number=7,
        date="2026-05-10",
        character_anchor_images=[anchor],
        setup_description="warm kitchen",
        keyframes=[Keyframe(prompt="face-on", duration_s=5.0)],
        script_text="Hook stat comment.",
        voice_direction="warm",
        output_dir=tmp_path,
    )


def _beats_all_typography() -> list[Beat]:
    return [
        Beat(id="b01", text="Hook.", role="typography", emphasis="high",
             shot_intent="hook", target_seconds=2.0),
        Beat(id="b02", text="Body.", role="typography", emphasis="mid",
             shot_intent="reveal", target_seconds=3.0),
        Beat(id="b03", text="Stat.", role="typography", emphasis="high",
             shot_intent="stat reveal", target_seconds=3.0),
        Beat(id="b04", text="Cta.", role="typography", emphasis="mid",
             shot_intent="cta", target_seconds=3.0),
    ]


def _timed_audio(wav: Path) -> TimedAudio:
    wav.parent.mkdir(parents=True, exist_ok=True)
    wav.write_bytes(b"\x00" * 32)  # contents don't matter for unit test
    return TimedAudio(
        wav_path=wav, total_duration_s=11.0,
        beat_windows={
            "b01": (0.0, 2.0), "b02": (2.0, 5.0),
            "b03": (5.0, 8.0), "b04": (8.0, 11.0),
        },
        word_timestamps=[],
    )


def _ship_critique() -> Critique:
    return Critique(
        overall_grade="ship",
        per_beat={
            bid: BeatGrade(beat_id=bid, grade="ship", reason="ok",
                           suggested_fix="", attributed_skill="compositor")
            for bid in ["b01", "b02", "b03", "b04"]
        },
        deterministic_checks={
            "subtitle_ok": True, "audio_rms_ok": True, "duration_drift_ok": True,
            "shot_boundary_alignment_ok": True,
        },
    )


def _tune_critique() -> Critique:
    return Critique(
        overall_grade="tune",
        per_beat={
            "b01": BeatGrade(beat_id="b01", grade="ship", reason="ok",
                             suggested_fix="", attributed_skill="compositor"),
            "b02": BeatGrade(beat_id="b02", grade="tune", reason="shot dull",
                             suggested_fix="swap", attributed_skill="compositor"),
            "b03": BeatGrade(beat_id="b03", grade="ship", reason="ok",
                             suggested_fix="", attributed_skill="compositor"),
            "b04": BeatGrade(beat_id="b04", grade="ship", reason="ok",
                             suggested_fix="", attributed_skill="compositor"),
        },
        deterministic_checks={
            "subtitle_ok": True, "audio_rms_ok": True, "duration_drift_ok": True,
            "shot_boundary_alignment_ok": True,
        },
    )


def _tier1_fail_critique() -> Critique:
    """Tier-1 failure forces no-retry path."""
    return Critique(
        overall_grade="reshoot",
        per_beat={"b01": BeatGrade(beat_id="b01", grade="reshoot", reason="x",
                                    suggested_fix="", attributed_skill="compositor")},
        deterministic_checks={
            "subtitle_ok": False,  # <-- hard stop
            "audio_rms_ok": True, "duration_drift_ok": True,
            "shot_boundary_alignment_ok": True,
        },
    )


def _install_patches(monkeypatch, tmp_path, critiques):
    """Patch every external call. `critiques` is the sequence of Critique
    objects `run_critic` will return on successive calls -- lets tests
    drive the retry loop deterministically."""
    calls = {
        "beat_writer": 0, "voice_director": 0, "shot_planner": 0,
        "compose_shots": 0, "run_critic": 0, "dm_critique": 0,
        "render_talking_head": 0,
    }

    def fake_beat_write(brief, **kwargs):
        calls["beat_writer"] += 1
        return _beats_all_typography()

    def fake_voice_direct(beats, artifact_dir, **kwargs):
        calls["voice_director"] += 1
        return _timed_audio(artifact_dir / "voice" / "joined.wav")

    def fake_shot_plan(beats, timed_audio, *, inputs=None):
        calls["shot_planner"] += 1
        return [
            Shot(beat_id=b.id, kind="typography",
                 start_s=timed_audio.beat_windows[b.id][0],
                 end_s=timed_audio.beat_windows[b.id][1],
                 params={"lines": [{"text": b.text.upper()}]})
            for b in beats
        ]

    def fake_compose(shots, timed_audio, out_mp4, **kwargs):
        calls["compose_shots"] += 1
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        out_mp4.write_bytes(b"\x00\x00\x00\x20ftyp" + b"\x00" * 32)
        return out_mp4

    iterator = iter(critiques)

    def fake_critic(**kwargs):
        calls["run_critic"] += 1
        return next(iterator)

    def fake_dm(**kwargs):
        calls["dm_critique"] += 1
        return "fake-ts"

    def fake_hedra(brief, keyframe_image, audio):
        calls["render_talking_head"] += 1
        mp4 = brief.output_dir / "hedra" / f"day{brief.day_number:03d}.mp4"
        mp4.parent.mkdir(parents=True, exist_ok=True)
        mp4.write_bytes(b"\x00" * 32)
        return mp4

    monkeypatch.setattr(orchestrator.beat_writer, "write", fake_beat_write)
    monkeypatch.setattr(orchestrator.voice_director, "direct", fake_voice_direct)
    monkeypatch.setattr(orchestrator.shot_planner, "plan", fake_shot_plan)
    monkeypatch.setattr(orchestrator, "compose_shots", fake_compose)
    monkeypatch.setattr(orchestrator, "run_critic", fake_critic)
    monkeypatch.setattr(orchestrator, "dm_critique", fake_dm)
    monkeypatch.setattr(orchestrator, "render_talking_head", fake_hedra)

    return calls


def test_run_v2_ship_on_first_try_writes_full_artifact_tree(monkeypatch, tmp_path):
    calls = _install_patches(monkeypatch, tmp_path, [_ship_critique()])
    brief = _brief(tmp_path)

    final = orchestrator.run_v2(brief, reply_count=None)

    assert final.exists()
    assert calls["beat_writer"] == 1
    assert calls["voice_director"] == 1
    assert calls["shot_planner"] == 1
    assert calls["compose_shots"] == 1
    assert calls["run_critic"] == 1
    # No presenter beats in the fixture -> Hedra not called.
    assert calls["render_talking_head"] == 0
    # DM is always sent, regardless of grade.
    assert calls["dm_critique"] == 1

    # Artifact tree persisted.
    for name in ("beats.json", "timed_audio.json", "shots.json",
                 "critique.json", "retries.json"):
        assert (brief.artifact_dir / name).exists(), name

    retries = json.loads((brief.artifact_dir / "retries.json").read_text())
    assert retries == {"attempts_per_beat": {}}


def test_run_v2_retries_tune_beat_then_ships(monkeypatch, tmp_path):
    # First critique: tune on b02 (attributed to compositor).
    # Retry round re-plans shots + re-renders; second critique ships.
    calls = _install_patches(
        monkeypatch, tmp_path, [_tune_critique(), _ship_critique()],
    )
    brief = _brief(tmp_path)

    orchestrator.run_v2(brief)

    # compose_shots + run_critic ran twice (initial + 1 retry).
    assert calls["compose_shots"] == 2
    assert calls["run_critic"] == 2
    # shot_planner re-ran on retry because the attributed skill was compositor
    # (which shares the re-plan branch in _apply_retry_jobs).
    assert calls["shot_planner"] == 2
    # Voice/beat writer should NOT re-run -- only compositor touched.
    assert calls["beat_writer"] == 1
    assert calls["voice_director"] == 1

    retries = json.loads((brief.artifact_dir / "retries.json").read_text())
    assert retries["attempts_per_beat"] == {"b02": 1}


def test_run_v2_no_retry_after_tier1_failure(monkeypatch, tmp_path):
    calls = _install_patches(
        monkeypatch, tmp_path,
        [_tier1_fail_critique(), _ship_critique()],  # 2nd never consumed
    )
    brief = _brief(tmp_path)

    orchestrator.run_v2(brief)

    # Exactly one compose + one critique; no retry despite grade=reshoot.
    assert calls["compose_shots"] == 1
    assert calls["run_critic"] == 1
    assert calls["shot_planner"] == 1


def test_run_v2_stops_after_max_retries(monkeypatch, tmp_path):
    # Three tune critiques in a row -- orchestrator runs the initial
    # render + 2 retry rounds, then exits even if still tune.
    critiques = [_tune_critique(), _tune_critique(), _tune_critique()]
    calls = _install_patches(monkeypatch, tmp_path, critiques)
    brief = _brief(tmp_path)

    orchestrator.run_v2(brief)

    # 1 initial render + 2 retry rounds = 3 compose/critique passes.
    assert calls["compose_shots"] == 3
    assert calls["run_critic"] == 3
    retries = json.loads((brief.artifact_dir / "retries.json").read_text())
    # b02 hits the 2-retry cap across rounds.
    assert retries["attempts_per_beat"] == {"b02": 2}


def test_run_v2_renders_hedra_when_any_presenter_beat(monkeypatch, tmp_path):
    # Mix an presenter beat into the draft so Hedra is required.
    def beats_with_presenter():
        b = _beats_all_typography()
        b[-1] = Beat(id="b04", text="Cta.", role="presenter", emphasis="mid",
                     shot_intent="cta", target_seconds=3.0)
        return b

    calls = _install_patches(monkeypatch, tmp_path, [_ship_critique()])
    monkeypatch.setattr(orchestrator.beat_writer, "write", lambda b, **k: beats_with_presenter())
    brief = _brief(tmp_path)

    orchestrator.run_v2(brief)
    assert calls["render_talking_head"] == 1
