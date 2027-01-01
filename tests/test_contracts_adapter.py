"""Tests for the Stage-1 contract adapter (Cue-pipeline state → contracts)."""

from __future__ import annotations

from pathlib import Path

from content_factory.reels_engine.lane_a.brief import ReelBrief, Keyframe
from content_factory.reels_engine.lane_a.contracts import (
    Beat, Shot, TimedAudio, TranscribedWordRef,
)
from content_factory.reels_engine.lane_a.contracts_adapter import (
    brief_to_beats,
    transcript_to_timed_audio,
    cues_to_shots,
)
from content_factory.reels_engine.lane_a.script_cues import Cue
from content_factory.reels_engine.lane_a.transcribe import (
    Transcript,
    TranscribedWord,
)


def _brief(script: str, cues: list[Cue] | None = None, tmp_path: Path | None = None) -> ReelBrief:
    anchor = (tmp_path or Path("/tmp")) / "anchor.png"
    anchor.write_bytes(b"\x89PNG")
    return ReelBrief(
        day_number=1, date="2026-05-10",
        character_anchor_images=[anchor],
        setup_description="...",
        keyframes=[Keyframe(prompt="p", duration_s=30.0)],
        script_text=script, cues=cues or [],
        output_dir=tmp_path or Path("/tmp"),
    )


def test_brief_to_beats_splits_on_sentence_boundaries(tmp_path: Path):
    brief = _brief(
        "Everyone with sourdough has heard the same two words. "
        "Lose weight. Take metformin. "
        "But here's what they don't tell you.",
        tmp_path=tmp_path,
    )
    beats = brief_to_beats(brief)
    assert len(beats) >= 3
    assert beats[0].id == "b01"
    assert beats[0].role == "presenter"       # no cues → presenter default
    assert beats[0].emphasis == "high"   # first beat is always high
    assert all(b.target_seconds > 0 for b in beats)


def test_brief_to_beats_maps_broll_cue_to_role(tmp_path: Path):
    # Cue clean_offset points into the second sentence.
    script = "Everyone has heard it. But here's what they don't tell you."
    cue_broll = Cue(kind="broll", prompt="research papers flipping",
                    clean_offset=len("Everyone has heard it. "))
    brief = _brief(script, cues=[cue_broll], tmp_path=tmp_path)
    beats = brief_to_beats(brief)
    # Beat containing the cue text should be role=broll
    roles = [b.role for b in beats]
    assert "broll" in roles


def test_brief_to_beats_emphasises_first_and_last(tmp_path: Path):
    script = "Hook sentence. Middle one. Another middle. The CTA."
    brief = _brief(script, tmp_path=tmp_path)
    beats = brief_to_beats(brief)
    assert beats[0].emphasis == "high"
    assert beats[-1].emphasis == "mid"   # CTA is mid (high reserved for hook)
    # At least one middle beat is 'mid'
    assert any(b.emphasis == "mid" for b in beats[1:-1])


def test_transcript_to_timed_audio_one_beat_fallback(tmp_path: Path):
    wav = tmp_path / "audio.wav"
    wav.write_bytes(b"RIFF")
    transcript = Transcript(
        text="Hello world.",
        words=[TranscribedWord(text="Hello", start_s=0.0, end_s=0.4),
               TranscribedWord(text="world", start_s=0.5, end_s=0.9)],
    )
    ta = transcript_to_timed_audio(
        wav_path=wav, total_duration_s=10.0, transcript=transcript,
        beats=[Beat(id="b01", text="Hello world.", role="presenter",
                    emphasis="high", shot_intent="hook", target_seconds=10.0)],
    )
    assert ta.total_duration_s == 10.0
    assert ta.beat_windows == {"b01": (0.0, 10.0)}
    assert len(ta.word_timestamps) == 2
    assert isinstance(ta.word_timestamps[0], TranscribedWordRef)


def test_transcript_to_timed_audio_multi_beat_interpolated(tmp_path: Path):
    # Two beats sharing a 10s audio track; expect beat_windows to partition.
    wav = tmp_path / "audio.wav"
    wav.write_bytes(b"RIFF")
    transcript = Transcript(
        text="One two three four.",
        words=[
            TranscribedWord(text="One", start_s=0.0, end_s=0.4),
            TranscribedWord(text="two", start_s=1.5, end_s=1.9),
            TranscribedWord(text="three", start_s=5.0, end_s=5.4),
            TranscribedWord(text="four", start_s=8.5, end_s=8.9),
        ],
    )
    beats = [
        Beat(id="b01", text="One two.", role="presenter",
             emphasis="high", shot_intent="hook", target_seconds=5.0),
        Beat(id="b02", text="Three four.", role="presenter",
             emphasis="mid", shot_intent="land", target_seconds=5.0),
    ]
    ta = transcript_to_timed_audio(
        wav_path=wav, total_duration_s=10.0, transcript=transcript, beats=beats,
    )
    # b01 starts at 0, ends ≈ after "two" (~1.9s); b02 starts there, ends at 10
    assert ta.beat_windows["b01"][0] == 0.0
    assert ta.beat_windows["b02"][1] == 10.0
    assert ta.beat_windows["b01"][1] == ta.beat_windows["b02"][0]


def test_cues_to_shots_presenter_default(tmp_path: Path):
    beats = [
        Beat(id="b01", text="...", role="presenter", emphasis="high",
             shot_intent="hook", target_seconds=5.0),
        Beat(id="b02", text="...", role="presenter", emphasis="mid",
             shot_intent="land", target_seconds=5.0),
    ]
    ta = TimedAudio(
        wav_path=tmp_path / "a.wav", total_duration_s=10.0,
        beat_windows={"b01": (0.0, 5.0), "b02": (5.0, 10.0)},
        word_timestamps=[],
    )
    shots = cues_to_shots(beats=beats, timed_audio=ta, cues=[])
    assert [s.beat_id for s in shots] == ["b01", "b02"]
    assert all(s.kind == "presenter" for s in shots)
    assert shots[0].start_s == 0.0
    assert shots[-1].end_s == 10.0


def test_cues_to_shots_inserts_broll_segment(tmp_path: Path):
    beats = [
        Beat(id="b01", text="...", role="presenter", emphasis="high",
             shot_intent="hook", target_seconds=10.0),
    ]
    ta = TimedAudio(
        wav_path=tmp_path / "a.wav", total_duration_s=10.0,
        beat_windows={"b01": (0.0, 10.0)}, word_timestamps=[],
    )
    # B-roll cue landing at ~3s into the reel (already time-resolved by pipeline)
    cue = Cue(kind="broll", prompt="research pages", clean_offset=0, time_s=3.0)
    shots = cues_to_shots(beats=beats, timed_audio=ta, cues=[cue])
    kinds = [s.kind for s in shots]
    assert "broll" in kinds
    broll_shot = [s for s in shots if s.kind == "broll"][0]
    assert broll_shot.start_s == 3.0
    assert broll_shot.params.get("nova_prompt") == "research pages"
    # the presenter segments remain around the broll slot
    assert any(s.kind == "presenter" for s in shots)
