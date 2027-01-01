"""Tests for the v2 Compositor core primitives (non-rendering).

Rendering-path tests live in test_compositor_typography.py and will be
added per submodule; this file covers the pure string/builder helpers
and dispatch guards.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from content_factory.reels_engine.lane_a.compositor import compose_shots
from content_factory.reels_engine.lane_a.compositor.ffmpeg import (
    day_counter_drawtext,
    subtitle_drawtexts,
)
from content_factory.reels_engine.lane_a.contracts import Shot, TimedAudio
from content_factory.reels_engine.lane_a.subtitles import SubtitleCue


def _ta() -> TimedAudio:
    return TimedAudio(
        wav_path=Path("/tmp/fake.wav"),
        total_duration_s=10.0,
        beat_windows={"b01": (0.0, 10.0)},
        word_timestamps=[],
    )


def test_day_counter_drawtext_top_only():
    s = day_counter_drawtext(3, None, None)
    assert "Day 3" in s
    assert "drawtext=" in s
    # Only one drawtext when reply_count is absent.
    assert s.count("drawtext=") == 1


def test_day_counter_drawtext_with_replies():
    s = day_counter_drawtext(7, 42, 20.0)
    assert "Day 7" in s
    assert "Replies so far\\: 42" in s
    assert s.count("drawtext=") == 2
    # Bottom strip must be time-gated so the number doesn't sit on screen
    # for the whole reel.
    assert "enable=" in s


def test_subtitle_drawtexts_one_per_nonblank_line():
    cues = [
        SubtitleCue(text="HELLO WORLD", start_s=0.0, end_s=1.0),
        SubtitleCue(text="LINE ONE\nLINE TWO", start_s=1.0, end_s=2.0),
        SubtitleCue(text="ONLY\n", start_s=2.0, end_s=3.0),  # blank line stripped
    ]
    filters = subtitle_drawtexts(cues)
    assert len(filters) == 4  # 1 + 2 + 1
    # Each must have a between() time gate and the uppercased text.
    for f in filters:
        assert "between(t\\," in f
    assert any("HELLO WORLD" in f for f in filters)
    assert any("LINE TWO" in f for f in filters)


def test_subtitle_drawtexts_empty_cues_no_filters():
    assert subtitle_drawtexts([]) == []


def test_compose_shots_rejects_empty_shot_list(tmp_path: Path):
    with pytest.raises(ValueError, match="no shots supplied"):
        compose_shots([], _ta(), tmp_path / "out.mp4", work_dir=tmp_path)


def test_compose_shots_rejects_unsupported_kind(tmp_path: Path):
    # "mixed" isn't wired to a renderer in Stage 2 (planned for layered
    # shots later); compose_shots should reject rather than silently skip.
    shot = Shot(beat_id="b01", kind="mixed", start_s=0.0, end_s=1.0, params={})
    with pytest.raises(ValueError, match="unsupported shot.kind"):
        compose_shots([shot], _ta(), tmp_path / "out.mp4", work_dir=tmp_path)
