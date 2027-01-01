"""v2 Compositor.

Each submodule exports a `render_<kind>_shot(shot, timed_audio, out_mp4)`
pure function that renders a single Shot to one MP4 on disk. This
package init wires them together into `compose_shots`, which produces
the final, audio-muxed MP4 from a list of Shots + a TimedAudio.

Submodules:
  typography.py   -- kinetic typography (PIL)           [Stage 2 Task 1]
  presenter.py         -- Hedra talking-head per-slice        [Stage 2 Task 2]
  broll.py        -- Nova 16:9 -> 9:16 crop               [Stage 2 Task 2]
  stills.py       -- Banana still + ffmpeg ken-burns      [Stage 2 Task 2]
  ffmpeg.py       -- concat / mux / subtitle / day-counter primitives
"""

from __future__ import annotations

import logging
from pathlib import Path

from ..contracts import Shot, TimedAudio
from ..subtitles import SubtitleCue
from .presenter import render_presenter_shot
from .broll import render_broll_shot
from .ffmpeg import (
    assert_fonts_present,
    concat_video,
    day_counter_drawtext,
    mux_audio,
    subtitle_drawtexts,
)
from .stills import render_stills_shot
from .typography import render_typography_shot

log = logging.getLogger(__name__)

_RENDERERS = {
    "presenter": render_presenter_shot,
    "broll": render_broll_shot,
    "stills": render_stills_shot,
    "typography": render_typography_shot,
}

__all__ = [
    "compose_shots",
    "render_presenter_shot",
    "render_broll_shot",
    "render_stills_shot",
    "render_typography_shot",
]


def compose_shots(
    shots: list[Shot],
    timed_audio: TimedAudio,
    out_mp4: Path,
    *,
    work_dir: Path,
    subtitle_cues: list[SubtitleCue] | None = None,
    day_number: int | None = None,
    reply_count: int | None = None,
) -> Path:
    """Render one MP4 from a sequence of Shots + a TimedAudio.

    Renders each shot to its own segment MP4 via the appropriate
    submodule, concatenates them, muxes the joined beat WAV, then
    overlays the subtitle cues (if any) and the day counter (if
    `day_number` is set). Returns the path to the final MP4.

    `work_dir` must exist; all intermediate segments + concat list land
    there. Caller owns cleanup.
    """
    if not shots:
        raise ValueError("compose_shots: no shots supplied")
    work_dir.mkdir(parents=True, exist_ok=True)

    # Shots are rendered in the order supplied. Timeline contiguity is
    # the Shot Planner's responsibility; the Compositor trusts its input.
    parts: list[Path] = []
    for i, shot in enumerate(shots):
        renderer = _RENDERERS.get(shot.kind)
        if renderer is None:
            raise ValueError(
                f"compose_shots: unsupported shot.kind={shot.kind!r} at idx {i}"
            )
        part = work_dir / f"seg_{i:03d}_{shot.kind}.mp4"
        renderer(shot, timed_audio, part)
        parts.append(part)

    silent = work_dir / "concat_silent.mp4"
    concat_video(parts, silent, work_dir=work_dir)

    drawtext_parts: list[str] = []
    if day_number is not None and day_number > 0:
        assert_fonts_present()
        drawtext_parts.append(
            day_counter_drawtext(day_number, reply_count, timed_audio.total_duration_s)
        )
    if subtitle_cues:
        assert_fonts_present()
        drawtext_parts += subtitle_drawtexts(subtitle_cues)
    drawtext = ",".join(p for p in drawtext_parts if p) or None

    mux_audio(silent, timed_audio.wav_path, out_mp4, drawtext=drawtext)
    log.info("[compositor] wrote %s (%d shots)", out_mp4, len(shots))
    return out_mp4
