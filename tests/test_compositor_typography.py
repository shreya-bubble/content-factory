"""Tests for the v2 Compositor typography submodule."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from content_factory.reels_engine.lane_a.compositor.typography import (
    TARGET_H,
    TARGET_W,
    TypeLine,
    _fitted_size,
    _params_to_lines,
    render_typography_shot,
)
from content_factory.reels_engine.lane_a.contracts import Shot, TimedAudio


# --- pure-function tests --------------------------------------------------


def test_typeline_defaults():
    tl = TypeLine(text="HELLO")
    assert tl.size == 110
    assert tl.accent is False
    assert tl.playfair is False
    assert tl.stroke_px == 0


def test_fitted_size_shrinks_wide_line():
    # A line that's clearly wider than TARGET_W - 2*60 at size 140 should
    # shrink below 140. We don't assert an exact size because that depends
    # on the rendered metrics of DMSans, only that shrinking happened.
    wide = TypeLine(text="DON'T TELL YOU OVERFLOWING LINE", size=140)
    fitted = _fitted_size(wide)
    assert fitted < 140


def test_fitted_size_leaves_narrow_line_alone():
    narrow = TypeLine(text="OK", size=80)
    assert _fitted_size(narrow) == 80


# --- params parser --------------------------------------------------------


def test_params_to_lines_minimal():
    params = {"lines": [{"text": "HELLO"}, {"text": "WORLD", "accent": True}]}
    lines = _params_to_lines(params)
    assert len(lines) == 2
    assert lines[0].text == "HELLO"
    assert lines[0].accent is False
    assert lines[1].accent is True


def test_params_to_lines_rejects_unknown_key():
    # Typos must fail loudly, not silently fall through to default.
    params = {"lines": [{"text": "HELLO", "color": "coral"}]}  # "color" is wrong
    with pytest.raises(ValueError, match="unknown keys"):
        _params_to_lines(params)


def test_params_to_lines_rejects_missing_text():
    params = {"lines": [{"size": 110}]}
    with pytest.raises(ValueError, match="missing required 'text'"):
        _params_to_lines(params)


def test_params_to_lines_rejects_empty_lines():
    with pytest.raises(ValueError, match="no 'lines'"):
        _params_to_lines({})


def test_params_to_lines_rejects_non_dict_line():
    with pytest.raises(ValueError, match="must be a dict"):
        _params_to_lines({"lines": ["HELLO"]})


# --- render_typography_shot guards ----------------------------------------


def _ta() -> TimedAudio:
    return TimedAudio(
        wav_path=Path("/tmp/fake.wav"),
        total_duration_s=10.0,
        beat_windows={"b01": (0.0, 5.0)},
        word_timestamps=[],
    )


def test_render_rejects_wrong_shot_kind(tmp_path: Path):
    shot = Shot(
        beat_id="b01", kind="presenter", start_s=0.0, end_s=1.0,
        params={"lines": [{"text": "HELLO"}]},
    )
    with pytest.raises(ValueError, match="shot.kind"):
        render_typography_shot(shot, _ta(), tmp_path / "out.mp4")


def test_render_rejects_nonpositive_duration(tmp_path: Path):
    shot = Shot(
        beat_id="b01", kind="typography", start_s=5.0, end_s=5.0,
        params={"lines": [{"text": "HELLO"}]},
    )
    with pytest.raises(ValueError, match="non-positive duration"):
        render_typography_shot(shot, _ta(), tmp_path / "out.mp4")


# --- integration: actually render 1s --------------------------------------


@pytest.mark.skipif(
    not Path("/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg").exists()
    and subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0,
    reason="ffmpeg not available",
)
def test_render_produces_playable_mp4(tmp_path: Path):
    """End-to-end: render 1 second of kinetic type, confirm the MP4 is
    readable and matches TARGET_W x TARGET_H."""
    shot = Shot(
        beat_id="b01", kind="typography", start_s=0.0, end_s=1.0,
        params={
            "lines": [
                {"text": "HELLO"},
                {"text": "WORLD", "accent": True},
            ],
        },
    )
    out = tmp_path / "typography.mp4"
    rendered = render_typography_shot(shot, _ta(), out)
    assert rendered == out
    assert out.exists()
    assert out.stat().st_size > 0

    # ffprobe sanity
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=width,height,codec_name", "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True,
    )
    fields = probe.stdout.strip().split(",")
    assert fields[0] == "h264"
    assert int(fields[1]) == TARGET_W
    assert int(fields[2]) == TARGET_H
