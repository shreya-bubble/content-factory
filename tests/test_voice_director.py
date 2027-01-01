"""Tests for voice_director -- WAV join + beat windowing.

EL synthesis + AWS Transcribe are network calls; we monkey-patch the
synth entry point with a local sine-wave writer so the join + windowing
logic runs without leaving the box.
"""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import pytest

from content_factory.reels_engine.lane_a import voice_director
from content_factory.reels_engine.lane_a.contracts import Beat
from content_factory.reels_engine.lane_a.voice_director import (
    _concat_wavs,
    _wav_duration,
    direct,
)


def _write_tone(path: Path, duration_s: float, rate: int = 22050,
                freq: int = 440, amplitude: int = 8000) -> None:
    n = int(rate * duration_s)
    samples = [int(amplitude * math.sin(2 * math.pi * freq * i / rate)) for i in range(n)]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack(f"<{n}h", *samples))


def test_wav_duration_reads_frames_and_rate(tmp_path):
    wav = tmp_path / "t.wav"
    _write_tone(wav, 1.5)
    assert _wav_duration(wav) == pytest.approx(1.5, abs=0.01)


def test_concat_wavs_sums_durations_plus_pads(tmp_path):
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    c = tmp_path / "c.wav"
    out = tmp_path / "joined.wav"
    _write_tone(a, 1.0)
    _write_tone(b, 0.5)
    _write_tone(c, 0.75)
    total = _concat_wavs([a, b, c], out, pad_s=0.1)
    # 1.0 + 0.1 + 0.5 + 0.1 + 0.75 = 2.45
    assert total == pytest.approx(2.45, abs=0.01)
    # Duration of the output file matches.
    assert _wav_duration(out) == pytest.approx(total, abs=0.01)


def test_concat_wavs_rejects_empty():
    with pytest.raises(ValueError, match="no inputs"):
        _concat_wavs([], Path("/tmp/x.wav"), pad_s=0.1)


def test_concat_wavs_rejects_format_mismatch(tmp_path):
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    _write_tone(a, 0.5, rate=22050)
    # Write b at a different sample rate.
    _write_tone(b, 0.5, rate=16000)
    with pytest.raises(ValueError, match="wav format mismatch"):
        _concat_wavs([a, b], tmp_path / "out.wav", pad_s=0.0)


def test_direct_builds_timed_audio_with_windows(tmp_path, monkeypatch):
    # Monkey-patch the synth + voice-id resolution so we don't hit EL.
    monkeypatch.setattr(voice_director, "_resolve_voice_id", lambda: "fake-voice")

    def fake_synth(beat, voice_id, out_wav):
        # Duration is proportional to target_seconds so windows are
        # predictable, and we don't need EL's rate limits.
        _write_tone(out_wav, beat.target_seconds)

    monkeypatch.setattr(voice_director, "_synthesize_beat", fake_synth)

    beats = [
        Beat(id="b01", text="Hook.", role="typography", emphasis="high",
             shot_intent="hook", target_seconds=2.0),
        Beat(id="b02", text="Reveal.", role="typography", emphasis="mid",
             shot_intent="reveal", target_seconds=3.0),
        Beat(id="b03", text="CTA.", role="presenter", emphasis="mid",
             shot_intent="cta", target_seconds=4.0),
    ]
    ta = direct(beats, tmp_path, skip_transcribe=True)

    # Total = 2 + 0.1 + 3 + 0.1 + 4 = 9.2
    assert ta.total_duration_s == pytest.approx(9.2, abs=0.02)
    assert ta.wav_path == tmp_path / "voice" / "joined.wav"
    assert ta.wav_path.exists()

    # First beat window [0, 2.1), second [2.1, 5.2), third [5.2, 9.2)
    b01 = ta.beat_windows["b01"]
    b02 = ta.beat_windows["b02"]
    b03 = ta.beat_windows["b03"]
    assert b01[0] == pytest.approx(0.0, abs=0.02)
    assert b01[1] == pytest.approx(2.1, abs=0.05)
    assert b02[0] == pytest.approx(2.1, abs=0.05)
    assert b02[1] == pytest.approx(5.2, abs=0.05)
    assert b03[0] == pytest.approx(5.2, abs=0.05)
    # Last window clamped to total_duration_s (no trailing pad counted).
    assert b03[1] == pytest.approx(ta.total_duration_s, abs=0.02)


def test_direct_skips_resynth_when_beat_wav_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(voice_director, "_resolve_voice_id", lambda: "fake-voice")
    call_count = {"n": 0}

    def fake_synth(beat, voice_id, out_wav):
        call_count["n"] += 1
        _write_tone(out_wav, beat.target_seconds)

    monkeypatch.setattr(voice_director, "_synthesize_beat", fake_synth)

    # Pre-populate b01.wav so direct() must skip synth for that beat.
    (tmp_path / "voice").mkdir()
    _write_tone(tmp_path / "voice" / "b01.wav", 2.0)

    beats = [
        Beat(id="b01", text="Hook.", role="presenter", emphasis="high",
             shot_intent="hook", target_seconds=2.0),
        Beat(id="b02", text="CTA.", role="presenter", emphasis="mid",
             shot_intent="cta", target_seconds=3.0),
    ]
    direct(beats, tmp_path, skip_transcribe=True)
    # Only b02 should have triggered synthesis.
    assert call_count["n"] == 1


def test_direct_raises_on_empty_beats(tmp_path):
    with pytest.raises(ValueError, match="no beats"):
        direct([], tmp_path)
