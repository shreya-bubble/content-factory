"""PIL-based kinetic typography — v2 Compositor submodule.

Renders per-frame PNGs with Pillow and stitches via ffmpeg. Each line
is revealed word-by-word with a subtle scale+fade and a brand accent
rule. Hierarchy is carried by size (80-140px range) + weight (we only
have DMSans Regular, so we fake weight via stroke width).

Two render modes:
  render_kinetic               — solid background (hook/stat beats)
  render_kinetic_over_underlay — composite over darkened Nova B-roll

Public entrypoint for the pipeline is `render_typography_shot(shot, ...)`
which reads `shot.params["lines"]` + optional `underlay_mp4` and
dispatches to the right mode.

Output: one MP4 at TARGET_W x TARGET_H, no audio. Caller overlays audio.
"""
from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .... import brand
from ..contracts import Shot, TimedAudio

log = logging.getLogger(__name__)


REPO = Path(__file__).resolve().parents[5]
FONT_DM_SANS = REPO / "assets" / "fonts" / "DMSans.ttf"
FONT_PLAYFAIR = REPO / "assets" / "fonts" / "PlayfairDisplay.ttf"

TARGET_W = 1080
TARGET_H = 1920
TARGET_FPS = 30

# Brand colours, from config/brand.yaml.
BACKGROUND = brand.colour("video_background")
TEXT = brand.colour("video_text")
ACCENT = brand.colour("video_accent")       # for the key payoff words
DIM_TEXT = tuple(int(c * 0.7) for c in TEXT)  # for lesser lines


@dataclass(frozen=True)
class TypeLine:
    """One line of kinetic type.

    text: the words to render (uppercase cast applied downstream)
    size: font size in px
    accent: True -> accent colour; False -> normal text
    playfair: True -> serif (Playfair Display) for emphasis; False -> DMSans
    stroke_px: extra stroke to fake bold weight
    """
    text: str
    size: int = 110
    accent: bool = False
    playfair: bool = False
    stroke_px: int = 0


def _font(size: int, playfair: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_PLAYFAIR if playfair else FONT_DM_SANS
    return ImageFont.truetype(str(path), size)


_SAFE_MARGIN_PX = 60


def _fitted_size(line: TypeLine) -> int:
    """Shrink `line.size` until the full line fits inside the safe width."""
    budget = TARGET_W - 2 * _SAFE_MARGIN_PX
    size = line.size
    while size > 24:
        font = _font(size, line.playfair)
        w = _text_size(font, line.text.upper(), line.stroke_px)[0]
        if w <= budget:
            return size
        size -= 4
    return size


def _word_boxes(line: TypeLine) -> list[tuple[str, tuple[int, int, int, int]]]:
    """For each word, compute (word, bbox) using the line's (possibly shrunk) font.

    Edge cases: long lines like "DON'T TELL YOU" at size 140 overflow the
    1080px canvas. We auto-shrink to fit the safe width so the reader never
    sees clipping. Caller should also use `_fitted_size` when doing its own
    layout math (e.g., computing line heights).
    """
    size = _fitted_size(line)
    font = _font(size, line.playfair)
    out: list[tuple[str, tuple[int, int, int, int]]] = []
    words = line.text.upper().split()
    full_text = " ".join(words)
    full_w = _text_size(font, full_text, line.stroke_px)[0]
    start_x = (TARGET_W - full_w) // 2
    cursor_x = start_x
    for i, w in enumerate(words):
        w_w, w_h = _text_size(font, w, line.stroke_px)
        out.append((w, (cursor_x, 0, cursor_x + w_w, w_h)))
        cursor_x += w_w
        if i < len(words) - 1:
            cursor_x += _text_size(font, " ", line.stroke_px)[0]
    return out


def _text_size(font: ImageFont.FreeTypeFont, text: str, stroke: int = 0) -> tuple[int, int]:
    """Width + ascent height for `text` at this font."""
    bbox = font.getbbox(text, stroke_width=stroke)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _smoothstep(t: float) -> float:
    """0-1 eased."""
    if t <= 0:
        return 0.0
    if t >= 1:
        return 1.0
    return t * t * (3 - 2 * t)


def render_kinetic(
    lines: list[TypeLine],
    duration_s: float,
    out_mp4: Path,
    *,
    bg: tuple[int, int, int] = BACKGROUND,
    accent_rule: bool = True,
) -> Path:
    """Render a kinetic typography beat.

    Lines appear one after another, word-by-word. Each word's animation:
    - 0-0.25s: alpha 0→1, scale 0.92→1.0 (eased)
    - sustains through to end
    Last line (usually the payoff) gets a 6px accent underline rule that
    draws in from left to right once the line is fully revealed.

    All lines share the frame; final state = all words at full opacity.
    """
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    # Layout: use the fitted (maybe-shrunk) per-line size so wide lines like
    # "DON'T TELL YOU" don't clip the 1080px canvas. Stack vertically with
    # 40px padding, centre the stack.
    n_lines = len(lines)
    fitted_sizes = [_fitted_size(line) for line in lines]
    line_heights: list[int] = []
    for line, size in zip(lines, fitted_sizes):
        font = _font(size, line.playfair)
        _, h = _text_size(font, line.text.upper(), line.stroke_px)
        line_heights.append(h)
    pad_y = 40
    total_h = sum(line_heights) + pad_y * (n_lines - 1)
    base_y = (TARGET_H - total_h) // 2

    # Compute per-word timing. Each line gets an equal time budget across
    # the beat. Within a line, words reveal in sequence over the first 60%
    # of that line's slot; the remaining 40% is "hold" before the next line
    # starts.
    t_per_line = duration_s / n_lines
    word_reveal_per = 0.22          # seconds — each word fades in over this
    line_lead_s = 0.12              # lead before first word of a line appears
    hold_fraction = 0.35            # of the slot, reserved for "hold"

    # Build (start_t, end_t_sustain, x, y, line_idx, word_idx, word) list.
    events = []
    for li, line in enumerate(lines):
        line_start = li * t_per_line
        boxes = _word_boxes(line)
        n_words = len(boxes)
        reveal_window = t_per_line * (1 - hold_fraction) - line_lead_s
        per_word = reveal_window / max(1, n_words)
        for wi, (word, (x0, _, x1, h)) in enumerate(boxes):
            start_t = line_start + line_lead_s + wi * per_word
            y = base_y + sum(line_heights[:li]) + pad_y * li
            events.append((start_t, duration_s, line, word, x0, y, li, wi, n_words, fitted_sizes[li]))

    n_frames = int(duration_s * TARGET_FPS)
    log.info("[kinetic] rendering %d frames over %.2fs (%d lines)", n_frames, duration_s, n_lines)

    # Frame sequence into a tempdir
    tmp_dir = out_mp4.parent / (out_mp4.stem + "_frames")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for fi in range(n_frames):
        t = fi / TARGET_FPS
        img = Image.new("RGB", (TARGET_W, TARGET_H), bg)

        # Subtle vignette — makes the dark background feel textured.
        # Only do once and cache? Simple enough per-frame.
        # (Skipped for speed; the background is dark enough.)

        draw = ImageDraw.Draw(img, "RGBA")

        for start_t, _end_t, line, word, x0, y, li, wi, n_words, fitted_size in events:
            if t < start_t:
                continue
            phase_raw = (t - start_t) / word_reveal_per
            alpha = _smoothstep(min(1.0, phase_raw))
            scale = 0.92 + 0.08 * alpha

            if line.accent:
                r, g, b = ACCENT
            elif fitted_size < 90:
                r, g, b = DIM_TEXT
            else:
                r, g, b = TEXT

            # Scale relative to the fitted size (already shrunk if needed),
            # not the requested size, so pop-in preserves the layout.
            font_size = max(20, int(fitted_size * scale))
            font = _font(font_size, line.playfair)
            w_w, w_h = _text_size(font, word, line.stroke_px)
            natural_font = _font(fitted_size, line.playfair)
            nat_w, nat_h = _text_size(natural_font, word, line.stroke_px)
            draw_x = x0 + (nat_w - w_w) // 2
            draw_y = y + (nat_h - w_h) // 2

            fill = (r, g, b, int(255 * alpha))
            stroke_fill = (0, 0, 0, int(160 * alpha))
            draw.text(
                (draw_x, draw_y), word,
                font=font, fill=fill,
                stroke_width=line.stroke_px,
                stroke_fill=stroke_fill,
            )

        # Accent underline rule under the final line, draws left→right once
        # that line is fully revealed. Use the fitted (maybe-shrunk) size
        # so the rule width matches what's actually on screen, and pad the
        # rule below the descender so it never intersects letterforms.
        if accent_rule and lines and lines[-1].accent:
            final_line = lines[-1]
            final_size = fitted_sizes[-1]
            final_font = _font(final_size, final_line.playfair)
            final_w, final_h = _text_size(final_font, final_line.text.upper(), final_line.stroke_px)
            final_x0 = (TARGET_W - final_w) // 2
            # descender estimate: `_text_size` returns ascent-only height;
            # add ~22% of size for the baseline-to-descender gap so the rule
            # clears letter tails like Y, J, Q.
            descender_pad = int(final_size * 0.28)
            final_y = base_y + sum(line_heights[:-1]) + pad_y * (n_lines - 1) + final_h + descender_pad

            last_line_start = (n_lines - 1) * t_per_line
            reveal_window = t_per_line * (1 - hold_fraction) - line_lead_s
            final_words = final_line.text.split()
            last_word_start = last_line_start + line_lead_s + (
                (len(final_words) - 1) * (reveal_window / max(1, len(final_words)))
            )
            last_word_end = last_word_start + word_reveal_per

            if t >= last_word_end:
                rule_phase = (t - last_word_end) / 0.45
                rule_progress = _smoothstep(min(1.0, rule_phase))
                rule_w = int(final_w * rule_progress)
                rule_h = 8
                draw.rectangle(
                    (final_x0, final_y, final_x0 + rule_w, final_y + rule_h),
                    fill=(*ACCENT, 255),
                )

        img.save(tmp_dir / f"frame_{fi:05d}.png", "PNG")

    # Stitch with ffmpeg
    log.info("[kinetic] stitching %d frames → %s", n_frames, out_mp4.name)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", str(TARGET_FPS),
        "-i", str(tmp_dir / "frame_%05d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "veryfast", "-crf", "18",
        "-r", str(TARGET_FPS),
        str(out_mp4),
    ], check=True)

    # Clean up frames (keep the mp4)
    for p in tmp_dir.glob("frame_*.png"):
        p.unlink()
    tmp_dir.rmdir()
    return out_mp4


def render_kinetic_over_underlay(
    lines: list[TypeLine],
    duration_s: float,
    underlay_mp4: Path,
    out_mp4: Path,
) -> Path:
    """Same kinetic type, but rendered on top of an existing MP4 (Nova B-roll).

    We render text frames with RGBA transparency and composite via ffmpeg
    overlay. The underlay is darkened + slightly blurred so text dominates.
    """
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    # Render text-only PNGs with transparent background.
    n_lines = len(lines)
    fitted_sizes = [_fitted_size(line) for line in lines]
    line_heights: list[int] = []
    for line, size in zip(lines, fitted_sizes):
        font = _font(size, line.playfair)
        _, h = _text_size(font, line.text.upper(), line.stroke_px)
        line_heights.append(h)
    pad_y = 40
    total_h = sum(line_heights) + pad_y * (n_lines - 1)
    base_y = (TARGET_H - total_h) // 2

    t_per_line = duration_s / n_lines
    word_reveal_per = 0.22
    line_lead_s = 0.12
    hold_fraction = 0.35

    events = []
    for li, line in enumerate(lines):
        line_start = li * t_per_line
        boxes = _word_boxes(line)
        n_words = len(boxes)
        reveal_window = t_per_line * (1 - hold_fraction) - line_lead_s
        per_word = reveal_window / max(1, n_words)
        for wi, (word, (x0, _, x1, h)) in enumerate(boxes):
            start_t = line_start + line_lead_s + wi * per_word
            y = base_y + sum(line_heights[:li]) + pad_y * li
            events.append((start_t, duration_s, line, word, x0, y, li, wi, n_words, fitted_sizes[li]))

    n_frames = int(duration_s * TARGET_FPS)
    tmp_dir = out_mp4.parent / (out_mp4.stem + "_frames")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for fi in range(n_frames):
        t = fi / TARGET_FPS
        img = Image.new("RGBA", (TARGET_W, TARGET_H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img, "RGBA")

        for start_t, _end_t, line, word, x0, y, li, wi, n_words, fitted_size in events:
            if t < start_t:
                continue
            phase_raw = (t - start_t) / word_reveal_per
            alpha = _smoothstep(min(1.0, phase_raw))
            scale = 0.92 + 0.08 * alpha

            if line.accent:
                r, g, b = ACCENT
            else:
                r, g, b = TEXT

            font_size = max(20, int(fitted_size * scale))
            font = _font(font_size, line.playfair)
            w_w, w_h = _text_size(font, word, line.stroke_px)
            natural_font = _font(fitted_size, line.playfair)
            nat_w, nat_h = _text_size(natural_font, word, line.stroke_px)
            draw_x = x0 + (nat_w - w_w) // 2
            draw_y = y + (nat_h - w_h) // 2

            fill = (r, g, b, int(255 * alpha))
            stroke_fill = (0, 0, 0, int(220 * alpha))
            draw.text(
                (draw_x, draw_y), word,
                font=font, fill=fill,
                stroke_width=max(line.stroke_px, 4),
                stroke_fill=stroke_fill,
            )

        img.save(tmp_dir / f"frame_{fi:05d}.png", "PNG")

    # Composite: underlay darkened/blurred + text PNGs over.
    log.info("[kinetic] compositing %d frames over underlay → %s", n_frames, out_mp4.name)
    filter_complex = (
        f"[0:v]scale=-2:{TARGET_H},"
        f"crop={TARGET_W}:{TARGET_H}:(iw-{TARGET_W})/2:0,"
        f"eq=brightness=-0.32:saturation=0.55,"
        f"gblur=sigma=3,"
        f"trim=duration={duration_s:.3f},setpts=PTS-STARTPTS[bg];"
        f"[1:v]format=rgba[fg];"
        f"[bg][fg]overlay=0:0:shortest=1[out]"
    )
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(underlay_mp4),
        "-framerate", str(TARGET_FPS), "-i", str(tmp_dir / "frame_%05d.png"),
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "veryfast", "-crf", "18",
        "-r", str(TARGET_FPS),
        "-t", f"{duration_s:.3f}",
        str(out_mp4),
    ], check=True)

    for p in tmp_dir.glob("frame_*.png"):
        p.unlink()
    tmp_dir.rmdir()
    return out_mp4


# --- Adapter: Shot + TimedAudio -> rendered MP4 --------------------------


def _params_to_lines(params: dict[str, Any]) -> list[TypeLine]:
    """Coerce `shot.params["lines"]` into a `list[TypeLine]`.

    Missing fields default per the `TypeLine` dataclass. Raises
    `ValueError` on unknown keys so a Stage-2 Shot Planner bug that
    emits a typo (e.g. `"color"` instead of `"accent"`) fails loudly
    instead of silently rendering the default line.
    """
    raw_lines = params.get("lines") or []
    if not raw_lines:
        raise ValueError("typography shot has no 'lines' in params")

    allowed = {"text", "size", "accent", "playfair", "stroke_px"}
    out: list[TypeLine] = []
    for i, raw in enumerate(raw_lines):
        if not isinstance(raw, dict):
            raise ValueError(f"lines[{i}] must be a dict, got {type(raw).__name__}")
        bad = set(raw) - allowed
        if bad:
            raise ValueError(f"lines[{i}] has unknown keys: {sorted(bad)}")
        if "text" not in raw:
            raise ValueError(f"lines[{i}] missing required 'text'")
        out.append(TypeLine(
            text=str(raw["text"]),
            size=int(raw.get("size", 110)),
            accent=bool(raw.get("accent", False)),
            playfair=bool(raw.get("playfair", False)),
            stroke_px=int(raw.get("stroke_px", 0)),
        ))
    return out


def render_typography_shot(
    shot: Shot,
    timed_audio: TimedAudio,  # noqa: ARG001 — accepted for API symmetry
    out_mp4: Path,
) -> Path:
    """Render a single typography shot to `out_mp4`.

    Dispatches to `render_kinetic` (solid background) or
    `render_kinetic_over_underlay` (composite on a darkened Nova clip)
    based on whether `shot.params["underlay_mp4"]` is set.

    `timed_audio` is part of the API contract but unused here — the
    typography layer is silent; audio mux happens in a later pass.
    """
    if shot.kind != "typography":
        raise ValueError(f"render_typography_shot: shot.kind={shot.kind!r}, expected 'typography'")

    duration_s = shot.end_s - shot.start_s
    if duration_s <= 0:
        raise ValueError(f"typography shot has non-positive duration: {duration_s}s")

    lines = _params_to_lines(shot.params)
    accent_rule = bool(shot.params.get("accent_rule", True))
    underlay = shot.params.get("underlay_mp4")

    if underlay:
        return render_kinetic_over_underlay(
            lines=lines,
            duration_s=duration_s,
            underlay_mp4=Path(underlay),
            out_mp4=out_mp4,
        )
    return render_kinetic(
        lines=lines,
        duration_s=duration_s,
        out_mp4=out_mp4,
        accent_rule=accent_rule,
    )
