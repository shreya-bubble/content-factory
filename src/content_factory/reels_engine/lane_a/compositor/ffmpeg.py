"""ffmpeg primitives for the v2 Compositor.

Extracted from the legacy `compose.py` so each Compositor submodule
(presenter, broll, stills, typography) can build on a small, stable set of
helpers rather than reaching into the monolith.

Primitives exposed here:

  probe_duration(path)          -- ffprobe wall-clock duration
  concat_video(parts, out)      -- concat-demuxer for parts sharing codec+dims+fps
  mux_audio(video, audio, out)  -- map silent video + external audio, optional drawtext
  day_counter_drawtext(...)     -- "Day N" top-right overlay
  subtitle_drawtexts(cues)      -- full-coverage burn-in subtitle filter list

Each helper is a pure function of its inputs + a side-effect on disk.
No brief/Cue awareness -- the Compositor orchestrator supplies all state.
"""

from __future__ import annotations

import logging
import shlex
import subprocess
from pathlib import Path

from ..subtitles import SubtitleCue

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[5]
FONT_PLAYFAIR = REPO / "assets" / "fonts" / "PlayfairDisplay.ttf"
FONT_DM_SANS = REPO / "assets" / "fonts" / "DMSans.ttf"

TARGET_W = 1080
TARGET_H = 1920
TARGET_FPS = 30

SUBTITLE_FONTSIZE = 76
SUBTITLE_FONT_COLOR = "white"
SUBTITLE_BORDER_COLOR = "black"
SUBTITLE_BORDER_W = 6
SUBTITLE_LINE_HEIGHT_PX = 92
SUBTITLE_TOP_Y = 1280


def run(cmd: list[str], *, cwd: Path | None = None) -> None:
    log.info("[compositor.ffmpeg] $ %s", " ".join(shlex.quote(c) for c in cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def _esc_text(s: str) -> str:
    """Escape characters ffmpeg's drawtext parser interprets specially."""
    return (
        s.replace("\\", "\\\\")
         .replace(":", "\\:")
         .replace(",", "\\,")
         .replace("'", "\\'")
    )


def probe_duration(path: Path) -> float:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        check=True, capture_output=True, text=True,
    )
    return float(probe.stdout.strip())


def concat_video(parts: list[Path], out: Path, *, work_dir: Path | None = None) -> None:
    """Concat-demuxer pass. Every part must share codec + dims + fps already."""
    if not parts:
        raise ValueError("concat_video: parts list is empty")
    work = work_dir or out.parent
    work.mkdir(parents=True, exist_ok=True)
    list_file = work / "concat.txt"
    list_file.write_text(
        "".join(f"file '{p.resolve()}'\n" for p in parts), encoding="utf-8"
    )
    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(list_file),
        "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
        "-r", str(TARGET_FPS),
        str(out),
    ])


def mux_audio(
    silent_video: Path,
    audio_src: Path,
    out: Path,
    *,
    drawtext: str | None = None,
) -> None:
    """Attach `audio_src` to `silent_video`; optionally burn `drawtext`.

    When `drawtext` is None we stream-copy the video track. When a filter
    is supplied we re-encode at CRF 18 -- the text overlay forces a new
    pipe anyway, so a slightly higher-quality encode here costs nothing.
    """
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(silent_video),
        "-i", str(audio_src),
        "-map", "0:v:0", "-map", "1:a:0",
    ]
    if drawtext:
        cmd += ["-vf", drawtext]
        cmd += [
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "18",
        ]
    else:
        cmd += ["-c:v", "copy"]
    cmd += [
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        str(out),
    ]
    run(cmd)


def day_counter_drawtext(
    day_number: int,
    reply_count: int | None,
    total_seconds: float | None,
) -> str:
    """Top-right "Day N" plus optional bottom reply count."""
    top_text = _esc_text(f"Day {day_number}")
    filters = [
        f"drawtext=text='{top_text}':"
        f"fontfile={FONT_PLAYFAIR}:fontcolor=white:fontsize=42:"
        f"box=1:boxcolor=black@0.45:boxborderw=12:"
        f"x=w-tw-40:y=40"
    ]
    if reply_count is not None and total_seconds is not None:
        bottom_text = _esc_text(f"Replies so far: {reply_count}")
        start = max(0.0, total_seconds - 6.0)
        filters.append(
            f"drawtext=text='{bottom_text}':"
            f"fontfile={FONT_DM_SANS}:fontcolor=white:fontsize=36:"
            f"box=1:boxcolor=black@0.55:boxborderw=18:"
            f"x=(w-tw)/2:y=h-th-60:"
            f"enable='gte(t\\,{start:.2f})'"
        )
    return ",".join(filters)


def subtitle_drawtexts(cues: list[SubtitleCue]) -> list[str]:
    """One drawtext per wrapped line per cue, time-gated to each cue's span."""
    filters: list[str] = []
    for cue in cues:
        start = max(0.0, cue.start_s)
        end = max(start + 0.05, cue.end_s)
        lines = cue.text.split("\n")
        for line_idx, line in enumerate(lines):
            if not line.strip():
                continue
            y = SUBTITLE_TOP_Y + line_idx * SUBTITLE_LINE_HEIGHT_PX
            text = _esc_text(line.upper())
            filters.append(
                f"drawtext=text='{text}':"
                f"fontfile={FONT_DM_SANS}:"
                f"fontcolor={SUBTITLE_FONT_COLOR}:"
                f"fontsize={SUBTITLE_FONTSIZE}:"
                f"bordercolor={SUBTITLE_BORDER_COLOR}:borderw={SUBTITLE_BORDER_W}:"
                f"x=(w-tw)/2:y={y}:"
                f"enable='between(t\\,{start:.2f}\\,{end:.2f})'"
            )
    return filters


def assert_fonts_present() -> None:
    """Raise if the drawtext fonts are missing -- both overlay paths need them."""
    if not FONT_PLAYFAIR.exists() or not FONT_DM_SANS.exists():
        raise RuntimeError(
            f"missing fonts at {FONT_PLAYFAIR.parent}. Drop "
            "PlayfairDisplay-SemiBold.ttf and DMSans-Regular.ttf there "
            "(both SIL OFL; mirror from Google Fonts)."
        )
