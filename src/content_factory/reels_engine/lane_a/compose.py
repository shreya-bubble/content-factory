"""Final compose step.

Two render paths:

  1. Legacy (cues empty): just burn the "Day N" drawtext on
     top of the Hedra MP4 and stream-copy audio. Same as the pre-cues
     compose for backward compat with day-counter reels that don't have
     B-roll markers in their script yet.

  2. Cue-driven (cues non-empty): segment the Hedra MP4 along cue
     boundaries, swap B-roll segments for Nova Reel clips (cropped 9:16),
     apply zoom-in pulses to PUNCH windows, concat the segments, and mux
     the result with the original Hedra audio so the presenter's VO is unbroken.

Output is always one MP4 at `<output_dir>/final/dayNNN.mp4` (or
`<output_dir>/final/final.mp4` for non-counter reels).
"""

from __future__ import annotations

import json
import logging
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .brief import ReelBrief
from .broll import BrollClip
from .script_cues import Cue
from .subtitles import SubtitleCue

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[4]
FONT_PLAYFAIR = REPO_ROOT / "assets" / "fonts" / "PlayfairDisplay.ttf"
FONT_DM_SANS = REPO_ROOT / "assets" / "fonts" / "DMSans.ttf"

# Default Reel output dims. Hedra returns 9:16 already, so this is a
# pass-through scale unless the source ever changes; the segment-based
# pipeline still benefits from a single canonical target so concat works.
TARGET_W = 1080
TARGET_H = 1920
TARGET_FPS = 30

# B-roll spans 3s; PUNCH spans 0.6s. Tuning these is the easiest dial
# for "more cuts" vs "less cuts" if a reel feels too busy.
BROLL_SPAN_S = 3.0
PUNCH_SPAN_S = 0.6
PUNCH_ZOOM = 1.12   # 12% zoom-in feels emphatic without ripping the frame

# Full-coverage burn-in subtitles. Replaces the prior cherry-picked
# `[TEXT:]` stat callouts — IG-watched-
# without-sound is the norm and partial captions miss most of the script.
# Visual style: bold-looking white DM Sans with a heavy black border,
# centered, positioned mid-lower so it clears the presenter's face and the
# in-app overlay UI. No box; the heavy outline keeps it readable on
# any background (the presenter's kitchen, Nova B-roll, anything).
SUBTITLE_FONT = "DMSans.ttf"
SUBTITLE_FONTSIZE = 76
SUBTITLE_FONT_COLOR = "white"
SUBTITLE_BORDER_COLOR = "black"
SUBTITLE_BORDER_W = 6           # heavy stroke; reads as bold even at Regular weight
SUBTITLE_LINE_HEIGHT_PX = 92    # font size + comfortable leading
# Vertical anchor — top of the subtitle block. Leaves the presenter's face above
# (down to ~y=900 on 1920) and the IG UI bar below (~last 220px).
SUBTITLE_TOP_Y = 1280


def _run(cmd: list[str], *, cwd: Path | None = None) -> None:
    log.info("[lane_a.compose] $ %s", " ".join(shlex.quote(c) for c in cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def _esc_text(s: str) -> str:
    """Escape characters ffmpeg's filterchain parser interprets specially."""
    return (
        s.replace("\\", "\\\\")
         .replace(":", "\\:")
         .replace(",", "\\,")
         .replace("'", "\\'")
    )


def _probe_duration(path: Path) -> float:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        check=True, capture_output=True, text=True,
    )
    return float(probe.stdout.strip())


def _drawtext_filter(
    day_number: int,
    reply_count: int | None,
    total_seconds: float | None,
) -> str:
    """Drawtext overlay."""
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


def _subtitle_filters(subtitles: list[SubtitleCue]) -> list[str]:
    """Build a list of time-gated drawtext filters covering every subtitle cue.

    A multi-line cue (the wrap from `subtitles.chunk_to_cues`) is rendered
    as separate `drawtext` calls — one per line — at staggered y offsets,
    all gated to the same time window. drawtext does support multi-line
    via embedded `\\n`, but the filter-graph escaping is fiddly across
    shells; one drawtext per line is unambiguous and maps directly to
    what we see in IG-style captions.
    """
    filters: list[str] = []
    for cue in subtitles:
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


# ---- segment timeline -------------------------------------------------------


@dataclass(frozen=True)
class _Segment:
    """One slice of the final video timeline."""
    kind: str           # "presenter" | "punch" | "broll"
    start_s: float
    end_s: float
    broll_path: Path | None = None  # only for kind=="broll"


def _build_timeline(
    duration_s: float,
    cues: list[Cue],
    broll_paths: dict[str, Path],
) -> list[_Segment]:
    """Convert ordered cues into a list of disjoint segments covering [0, duration].

    Resolution rules: B-roll wins ties (a PUNCH inside a B-roll window is
    dropped — the talking-head isn't visible during B-roll, so a zoom on
    it would be invisible anyway).
    """
    # Build occupied spans for B-roll first. Span boundaries are rounded
    # to 3 decimals to match the rounding applied to `cuts` below — without
    # this, a cue with raw time_s 4.1473 produces a span starting at
    # 4.1473 but a cut at 4.147 (rounded), so the segment-classification
    # check `bs <= s` fails by 0.0003s and every span is misclassified
    # by one cut. Bug observed 2026-05-04 when every PUNCH/B-ROLL was
    # rendered as an adjacent PRESENTER segment and vice-versa.
    def _r(x: float) -> float:
        return round(x, 3)

    broll_spans: list[tuple[float, float, Path]] = []
    for c in cues:
        if c.kind != "broll" or c.time_s is None:
            continue
        path = broll_paths.get(c.prompt)
        if path is None:
            continue  # render failed; fall back to presenter for this beat
        start = _r(max(0.0, c.time_s))
        end = _r(min(duration_s, start + BROLL_SPAN_S))
        if end - start < 0.5:
            continue
        broll_spans.append((start, end, path))

    # PUNCH spans, dropping any that overlap a B-roll span.
    punch_spans: list[tuple[float, float]] = []
    for c in cues:
        if c.kind != "punch" or c.time_s is None:
            continue
        start = _r(max(0.0, c.time_s))
        end = _r(min(duration_s, start + PUNCH_SPAN_S))
        if end - start < 0.2:
            continue
        if any(bs <= start < be or bs < end <= be for bs, be, _ in broll_spans):
            continue
        punch_spans.append((start, end))

    # Walk the timeline, emitting the presenter/Punch/Broll segments in order.
    cuts: list[float] = [0.0, _r(duration_s)]
    for s, e, _p in broll_spans:
        cuts += [s, e]
    for s, e in punch_spans:
        cuts += [s, e]
    cuts = sorted(set(c for c in cuts if 0.0 <= c <= duration_s))

    segments: list[_Segment] = []
    for i in range(len(cuts) - 1):
        s, e = cuts[i], cuts[i + 1]
        if e - s < 0.05:
            continue
        broll = next(((bs, be, bp) for bs, be, bp in broll_spans if bs <= s < be), None)
        if broll is not None:
            segments.append(_Segment(kind="broll", start_s=s, end_s=e, broll_path=broll[2]))
            continue
        if any(ps <= s < pe for ps, pe in punch_spans):
            segments.append(_Segment(kind="punch", start_s=s, end_s=e))
            continue
        segments.append(_Segment(kind="presenter", start_s=s, end_s=e))
    return segments


def _encode_presenter(src: Path, seg: _Segment, out: Path, *, zoom: float = 1.0) -> None:
    """Trim the presenter's Hedra video to [start,end], optionally apply a static zoom.

    Audio is dropped per-segment — we mux the original Hedra audio in one
    pass at the end so cuts don't introduce micro-gaps in the VO.
    """
    duration = seg.end_s - seg.start_s
    vf = f"scale={TARGET_W}:{TARGET_H}:force_original_aspect_ratio=decrease,pad={TARGET_W}:{TARGET_H}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    if zoom > 1.001:
        zw = int(TARGET_W / zoom) // 2 * 2
        zh = int(TARGET_H / zoom) // 2 * 2
        vf += f",crop={zw}:{zh}:(iw-{zw})/2:(ih-{zh})/2,scale={TARGET_W}:{TARGET_H}"
    _run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{seg.start_s:.3f}", "-i", str(src), "-t", f"{duration:.3f}",
        "-an",
        "-vf", vf,
        "-r", str(TARGET_FPS),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
        str(out),
    ])


def _encode_broll(seg: _Segment, out: Path) -> None:
    """Take Nova's 16:9 MP4 and crop/scale it to the 9:16 target dim.

    Nova outputs 6s; we trim to the segment length (typ. 3s). Center-crop
    after scaling-up so the subject stays in frame; this is the standard
    "fill the vertical canvas" treatment for landscape stock.
    """
    assert seg.broll_path is not None
    duration = seg.end_s - seg.start_s
    # Scale so height matches target, then center-crop the width.
    vf = (
        f"scale=-2:{TARGET_H},"
        f"crop={TARGET_W}:{TARGET_H}:(iw-{TARGET_W})/2:0,"
        f"setsar=1"
    )
    _run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(seg.broll_path), "-t", f"{duration:.3f}",
        "-an",
        "-vf", vf,
        "-r", str(TARGET_FPS),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
        str(out),
    ])


def _concat(segments_dir: Path, parts: list[Path], out: Path) -> None:
    """Concat-demuxer pass. All parts must already share codec + dims + fps."""
    list_file = segments_dir / "concat.txt"
    list_file.write_text(
        "".join(f"file '{p.resolve()}'\n" for p in parts), encoding="utf-8"
    )
    _run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(list_file),
        "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
        "-r", str(TARGET_FPS),
        str(out),
    ])


def _mux_audio_and_overlay(
    silent_video: Path,
    audio_src: Path,
    out: Path,
    *,
    drawtext: str | None,
) -> None:
    """Final pass: take the concat'd silent video, attach Hedra's original
    audio (which was the presenter VO end-to-end, untouched by the segment logic),
    optionally burn the drawtext overlay, write the shipping MP4.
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
    _run(cmd)


# ---- public entry point -----------------------------------------------------


def compose_final(
    brief: ReelBrief,
    hedra_mp4: Path,
    reply_count: int | None = None,
    cues: list[Cue] | None = None,
    broll_clips: dict[str, BrollClip] | None = None,
    subtitles: list[SubtitleCue] | None = None,
) -> Path:
    """Render the shipping MP4.

    `cues` — placed cues (each with `time_s` resolved). When empty/None,
    we take the legacy talking-head path.

    `broll_clips` — prompt -> rendered Nova clip. Cues whose prompt is
    missing or maps to a None clip are silently skipped (we just stay on
    the presenter for that beat).

    `subtitles` — full-coverage caption cues from `subtitles.chunk_to_cues`.
    Burned in via drawtext at the final mux pass so they sit on top of
    both the presenter and B-roll segments.
    """
    if not hedra_mp4.exists():
        raise RuntimeError(f"missing Hedra source MP4: {hedra_mp4}")

    out_dir = brief.output_dir / "final"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = (
        out_dir / f"day{brief.day_number:03d}.mp4"
        if brief.day_number > 0
        else out_dir / "final.mp4"
    )

    # Cue-empty fast path: same behavior as the original compose so
    # day-counter reels (and any old smoke tests) keep working unchanged.
    cues = cues or []
    has_real_cues = any(c.time_s is not None for c in cues)
    if not has_real_cues:
        return _legacy_compose(brief, hedra_mp4, target, reply_count)

    duration = _probe_duration(hedra_mp4)
    broll_paths: dict[str, Path] = {}
    if broll_clips:
        for prompt, clip in broll_clips.items():
            if clip is not None:
                broll_paths[prompt] = clip.local_path

    segments = _build_timeline(duration, cues, broll_paths)
    log.info(
        "[lane_a.compose] %d segments (presenter=%d punch=%d broll=%d) over %.2fs",
        len(segments),
        sum(1 for s in segments if s.kind == "presenter"),
        sum(1 for s in segments if s.kind == "punch"),
        sum(1 for s in segments if s.kind == "broll"),
        duration,
    )

    seg_dir = out_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    parts: list[Path] = []
    for i, seg in enumerate(segments):
        part = seg_dir / f"seg_{i:03d}_{seg.kind}.mp4"
        if seg.kind == "broll":
            _encode_broll(seg, part)
        elif seg.kind == "punch":
            _encode_presenter(hedra_mp4, seg, part, zoom=PUNCH_ZOOM)
        else:
            _encode_presenter(hedra_mp4, seg, part, zoom=1.0)
        parts.append(part)

    silent = seg_dir / "concat_silent.mp4"
    _concat(seg_dir, parts, silent)

    drawtext_parts: list[str] = []
    if brief.day_number > 0 or subtitles:
        if not FONT_PLAYFAIR.exists() or not FONT_DM_SANS.exists():
            raise RuntimeError(
                f"missing fonts at {FONT_PLAYFAIR.parent}. Drop "
                f"PlayfairDisplay-SemiBold.ttf and DMSans-Regular.ttf there "
                f"(both SIL OFL; mirror from Google Fonts)."
            )
    if brief.day_number > 0:
        drawtext_parts.append(_drawtext_filter(brief.day_number, reply_count, duration))
    if subtitles:
        drawtext_parts += _subtitle_filters(subtitles)
    drawtext = ",".join(p for p in drawtext_parts if p) or None

    _mux_audio_and_overlay(silent, hedra_mp4, target, drawtext=drawtext)
    log.info("[lane_a.compose] wrote %s", target)
    return target


def _legacy_compose(
    brief: ReelBrief,
    hedra_mp4: Path,
    target: Path,
    reply_count: int | None,
) -> Path:
    """Original talking-head-only compose. Kept verbatim so behavior of
    cue-less reels is bit-for-bit unchanged.
    """
    if brief.day_number <= 0:
        _run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(hedra_mp4),
              "-c", "copy", "-movflags", "+faststart", str(target)])
        log.info("[lane_a.compose] no-overlay copy → %s", target)
        return target

    if not FONT_PLAYFAIR.exists() or not FONT_DM_SANS.exists():
        raise RuntimeError(
            f"missing fonts at {FONT_PLAYFAIR.parent}. Drop "
            f"PlayfairDisplay-SemiBold.ttf and DMSans-Regular.ttf there "
            f"(both are SIL Open Font Licensed; mirror from Google Fonts)."
        )

    duration = brief.total_seconds
    try:
        duration = _probe_duration(hedra_mp4)
    except (subprocess.CalledProcessError, ValueError):
        log.warning("[lane_a.compose] ffprobe failed, using brief.total_seconds")

    _run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(hedra_mp4),
        "-vf", _drawtext_filter(brief.day_number, reply_count, duration),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "18",
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(target),
    ])
    log.info("[lane_a.compose] wrote %s", target)
    return target
