"""Composite a locked-template text overlay onto a generated image.

Anchors the AI image to a specific claim from the post so it reads less like
generic stock-AI and more like a scroll-stopper tied to the body copy. The
overlay sits on the LEFT third of the image — the image generator is asked to
leave white space there so the overlay has a clean backdrop.

Two style variants:
  - "card"  — a small card with text on it
  - "clean" — no panel at all; text with a stroke for
              contrast-agnostic legibility against any generated background

Two copy templates (chosen by Haiku):
  - pull_quote: one short line, Playfair Display display serif.
  - myth_fact: labelled MYTH/FACT pair, DM Sans.

Colours and the name drawn on the picture come from config/brand.yaml.

The overlay step is always best-effort: a missing font, bad image path, or
unknown template should never break drafting. On any failure we log and return
None so run_draft falls back to the plain image.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import brand

try:
    import cv2
    _HAVE_CV2 = True
except Exception:
    cv2 = None  # type: ignore[assignment]
    _HAVE_CV2 = False

# Brand colours (RGBA), from config/brand.yaml
ACCENT = (*brand.colour("accent"), 255)
TEXT = (*brand.colour("text"), 255)
CARD = (*brand.colour("card"), 255)
CARD_FILL = (*brand.colour("card"), 235)  # slightly see-through

_FONTS_DIR = Path(__file__).resolve().parents[3] / "assets" / "fonts"
_DM_SANS = _FONTS_DIR / "DMSans.ttf"
_PLAYFAIR = _FONTS_DIR / "PlayfairDisplay.ttf"

_FALLBACK_FONTS = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]

# Style variants exposed to callers
STYLE_CARD = "card"
STYLE_CLEAN = "clean"
DEFAULT_STYLE = STYLE_CARD

# Face-detection padding: extend detected face bboxes this fraction on each
# side before overlap-checking, so the card leaves air around the head, not
# just the tight face box. 0.30 = +30% on each side.
_FACE_BUFFER = 0.30


def _detect_faces(pil_image: Image.Image) -> list[tuple[int, int, int, int]]:
    """Return face bounding boxes (x, y, w, h) found in the image.

    Uses OpenCV's frontal + profile Haar cascades — cheap, deterministic, good
    enough for "don't cover the face" placement. Returns [] if OpenCV isn't
    available or no faces detected.
    """
    if not _HAVE_CV2:
        return []
    try:
        bgr = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        cascade_dir = Path(cv2.data.haarcascades)
        boxes: list[tuple[int, int, int, int]] = []
        for cascade_file in ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml"):
            cascade = cv2.CascadeClassifier(str(cascade_dir / cascade_file))
            found = cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )
            for (x, y, w, h) in found:
                boxes.append((int(x), int(y), int(w), int(h)))
        return boxes
    except Exception as exc:
        print(f"  [overlay] face detection failed (non-fatal): {exc}")
        return []


def _padded(box: tuple[int, int, int, int], img_w: int, img_h: int) -> tuple[int, int, int, int]:
    x, y, w, h = box
    pad_x = int(w * _FACE_BUFFER)
    pad_y = int(h * _FACE_BUFFER)
    nx = max(0, x - pad_x)
    ny = max(0, y - pad_y)
    nw = min(img_w - nx, w + 2 * pad_x)
    nh = min(img_h - ny, h + 2 * pad_y)
    return (nx, ny, nw, nh)


def _rect_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix0, iy0 = max(ax, bx), max(ay, by)
    ix1, iy1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0
    return (ix1 - ix0) * (iy1 - iy0)


def _pick_card_xy(
    width: int,
    height: int,
    card_w: int,
    card_h: int,
    margin: int,
    face_boxes: list[tuple[int, int, int, int]],
) -> tuple[int, int]:
    """Pick a card top-left (x, y) that avoids face bboxes.

    Generates a dense candidate grid across the frame, prefers the brand-
    default left-middle when clear, then picks the zero-overlap candidate
    closest to the default. If no zero-overlap position exists, returns
    the least-overlapping candidate.
    """
    padded = [_padded(b, width, height) for b in face_boxes]

    # Dense candidate grid: 4 x-positions x 5 y-positions = 20 candidates.
    # Brand default is left-margin, middle-y; remaining candidates give
    # the face-avoidance pass room to move laterally AND vertically without
    # getting stuck at one of 8 corners.
    xs = [
        margin,                                    # left
        margin + (width - card_w - 2 * margin) // 3,   # left-center
        margin + 2 * (width - card_w - 2 * margin) // 3,  # right-center
        width - margin - card_w,                   # right
    ]
    ys = [
        margin,                                    # top
        (height - card_h) // 4,                    # upper-mid
        (height - card_h) // 2,                    # middle (brand default)
        3 * (height - card_h) // 4,                # lower-mid
        height - margin - card_h,                  # bottom
    ]
    # Order candidates: prefer the brand default (left, middle-y) first,
    # then left-column (bottom, upper-mid, top), then sweep right.
    preferred_default = (margin, (height - card_h) // 2)
    candidates: list[tuple[int, int]] = [preferred_default]
    for x in xs:
        for y in ys:
            if (x, y) != preferred_default:
                candidates.append((x, y))

    def total_overlap(pos: tuple[int, int]) -> int:
        x, y = pos
        card_rect = (x, y, card_w, card_h)
        return sum(_rect_overlap(card_rect, f) for f in padded)

    # First candidate with zero face overlap wins (which biases toward the
    # brand default when no faces are in the card zone at all).
    for pos in candidates:
        if total_overlap(pos) == 0:
            return pos

    # Every candidate overlaps at least one face. Pick the least-bad.
    return min(candidates, key=total_overlap)


def _load_font(family: str, size: int, weight: str = "Bold"):
    path = _DM_SANS if family == "dm_sans" else _PLAYFAIR
    if path.exists():
        try:
            font = ImageFont.truetype(str(path), size)
            try:
                font.set_variation_by_name(weight)
            except Exception:
                pass
            return font
        except Exception:
            pass
    for fp in _FALLBACK_FONTS:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _wrap(text: str, font, max_width: int, draw: ImageDraw.ImageDraw) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        trial = f"{cur} {w}"
        if draw.textlength(trial, font=font) <= max_width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _wrap_hard(
    text: str, font, max_width: int, draw: ImageDraw.ImageDraw
) -> list[str]:
    """Like `_wrap`, but also character-break any single token whose rendered
    width exceeds `max_width`. Guarantees every returned line fits.

    Used as the last-resort path in `_fit_lines` when the font is already at
    the minimum size and a pathological token still overflows.
    """
    words = text.split()
    if not words:
        return []

    # First, shatter any too-wide token into fitting chunks.
    safe_tokens: list[str] = []
    for w in words:
        if draw.textlength(w, font=font) <= max_width:
            safe_tokens.append(w)
            continue
        # Binary-search the longest prefix that fits, then recurse on remainder.
        rest = w
        while rest:
            lo, hi = 1, len(rest)
            best = 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if draw.textlength(rest[:mid], font=font) <= max_width:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            safe_tokens.append(rest[:best])
            rest = rest[best:]

    # Now run the normal greedy line-builder over the safe tokens.
    lines: list[str] = []
    cur = safe_tokens[0]
    for w in safe_tokens[1:]:
        trial = f"{cur} {w}"
        if draw.textlength(trial, font=font) <= max_width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _fit_lines(
    text: str,
    family: str,
    weight: str,
    max_font_size: int,
    min_font_size: int,
    text_w: int,
    max_lines: int,
    draw: ImageDraw.ImageDraw,
):
    """Pick the largest font size in [min_font_size .. max_font_size] at which
    `_wrap(text, font, text_w)[:max_lines]` has every line fitting `text_w`.

    If the floor is reached and a word still overflows, return `_wrap_hard`
    output at the floor size so no line ever exceeds `text_w`.

    Returns (font, lines). Caller reads `font.size` if it needs the chosen
    size for spacing math.
    """
    size = max_font_size
    while size >= min_font_size:
        font = _load_font(family, size, weight=weight)
        all_lines = _wrap(text, font, text_w, draw)
        lines = all_lines[:max_lines]
        widest = max(
            (draw.textlength(ln, font=font) for ln in lines), default=0
        )
        if widest <= text_w and len(all_lines) <= max_lines:
            # Both width and line-count fit; accept.
            return font, lines
        size -= 2
    # Floor hit. Width-fit via character-break. Warn if line-count was
    # still exceeded, because that truncates content mid-sentence.
    font = _load_font(family, min_font_size, weight=weight)
    all_lines = _wrap_hard(text, font, text_w, draw)
    lines = all_lines[:max_lines]
    if len(all_lines) > max_lines:
        import logging
        logging.getLogger("cf.overlay").warning(
            "overlay: text truncated from %d to %d lines at floor font=%dpt; "
            "content cut off. Full text: %r",
            len(all_lines), max_lines, min_font_size, text,
        )
    return font, lines


def compose_overlay(
    image_path: str,
    overlay_spec: dict[str, Any] | None,
    *,
    style: str = DEFAULT_STYLE,
) -> str | None:
    """Composite an overlay onto `image_path`. Returns new file path, or None.

    `style` is "card" (small card with text) or "clean" (no panel,
    text with a stroke). Overlays save to a suffixed path so the
    plain original is never overwritten.
    """
    if not overlay_spec:
        return None

    template = (overlay_spec.get("template") or "").strip().lower()
    if template in ("", "none"):
        return None
    if style not in (STYLE_CARD, STYLE_CLEAN):
        print(f"  [overlay] unknown style {style!r}; falling back to {DEFAULT_STYLE}")
        style = DEFAULT_STYLE

    try:
        src = Image.open(image_path).convert("RGBA")
    except Exception as exc:
        print(f"  [overlay] could not open image {image_path}: {exc}")
        return None

    width, height = src.size
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    # Face detection drives card placement on the card variant. The clean
    # variant has no panel so it doesn't need to avoid faces — the stroked
    # text reads over any pixel without occluding the subject.
    face_boxes = _detect_faces(src) if style == STYLE_CARD else []
    if face_boxes:
        print(f"  [overlay] detected {len(face_boxes)} face(s); card will avoid them")

    try:
        if template == "pull_quote":
            text = (overlay_spec.get("pull_quote") or "").strip()
            if not text:
                return None
            if style == STYLE_CARD:
                _pull_quote_card(draw, text, width, height, face_boxes)
            else:
                _pull_quote_clean(draw, text, width, height)
        elif template == "myth_fact":
            myth = (overlay_spec.get("myth") or "").strip()
            fact = (overlay_spec.get("fact") or "").strip()
            if not (myth and fact):
                return None
            if style == STYLE_CARD:
                _myth_fact_card(draw, myth, fact, width, height, face_boxes)
            else:
                _myth_fact_clean(draw, myth, fact, width, height)
        else:
            print(f"  [overlay] unknown template {template!r}; skipping")
            return None
    except Exception as exc:
        print(f"  [overlay] composition failed: {exc}")
        return None

    try:
        out = Image.alpha_composite(src, layer).convert("RGB")
        src_path = Path(image_path)
        suffix = "_overlay" if style == STYLE_CARD else "_overlay_clean"
        out_path = src_path.with_name(f"{src_path.stem}{suffix}.png")
        out.save(out_path, "PNG")
        return str(out_path)
    except Exception as exc:
        print(f"  [overlay] save failed: {exc}")
        return None


# ---- card style: narrow card with text ------------------

_CARD_WIDTH_RATIO = 0.42
_CARD_MARGIN_RATIO = 0.035


def _fit_mark(
    mark: str, size: int, max_w: int, draw: ImageDraw.ImageDraw
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Font for the brand name, made smaller until a long name fits."""
    font = _load_font("dm_sans", size, weight="Medium")
    while size > 12 and draw.textlength(mark, font=font) > max_w:
        size -= 1
        font = _load_font("dm_sans", size, weight="Medium")
    return font


def _pull_quote_card(
    draw: ImageDraw.ImageDraw,
    text: str,
    width: int,
    height: int,
    face_boxes: list[tuple[int, int, int, int]],
) -> None:
    margin = int(width * _CARD_MARGIN_RATIO)
    card_w = int(width * _CARD_WIDTH_RATIO)
    pad = int(card_w * 0.09)
    text_w = card_w - 2 * pad

    max_size = max(26, int(height * 0.062))
    # Floor is an absolute minimum, not height-scaled: a tall canvas
    # (1350px) shouldn't raise the floor to 56pt and prevent real
    # medical terms from fitting the 42% card width.
    min_size = 22
    # Shrink font to fit card width so long compound words (e.g.
    # "hyperinsulinaemia") never render past the card's right edge onto
    # the subject image. 7-line cap keeps portraits/vertical from
    # truncating.
    quote_font, lines = _fit_lines(
        text, "playfair", "Bold", max_size, min_size, text_w, 7, draw
    )
    quote_size = quote_font.size

    # 1.35x leading: Playfair Bold has tall ascenders + deep descenders;
    # 1.2x collides g/y tails into h/l heads on the next line.
    line_h = int(quote_size * 1.35)
    bar_h = max(4, int(height * 0.008))
    bar_w = max(48, int(card_w * 0.22))
    gap_after_bar = int(height * 0.022)

    mark_size = max(14, int(height * 0.028))
    mark = brand.mark()
    mark_font = _fit_mark(mark, mark_size, text_w, draw)
    gap_before_mark = int(height * 0.028)
    if not mark:
        gap_before_mark = mark_size = 0

    content_h = bar_h + gap_after_bar + line_h * len(lines) + gap_before_mark + mark_size
    card_h = content_h + 2 * pad

    card_x, card_y = _pick_card_xy(width, height, card_w, card_h, margin, face_boxes)

    draw.rectangle(
        [(card_x, card_y), (card_x + card_w, card_y + card_h)],
        fill=CARD_FILL,
    )

    y = card_y + pad
    draw.rectangle(
        [(card_x + pad, y), (card_x + pad + bar_w, y + bar_h)],
        fill=ACCENT,
    )
    y += bar_h + gap_after_bar

    for ln in lines:
        draw.text((card_x + pad, y), ln, font=quote_font, fill=TEXT)
        y += line_h

    y += gap_before_mark
    if mark:
        draw.text((card_x + pad, y), mark, font=mark_font, fill=ACCENT)


def _myth_fact_card(
    draw: ImageDraw.ImageDraw,
    myth: str,
    fact: str,
    width: int,
    height: int,
    face_boxes: list[tuple[int, int, int, int]],
) -> None:
    margin = int(width * _CARD_MARGIN_RATIO)
    card_w = int(width * _CARD_WIDTH_RATIO)
    pad = int(card_w * 0.09)
    text_w = card_w - 2 * pad

    label_size = max(16, int(height * 0.034))
    max_body_size = max(20, int(height * 0.05))
    # Floor is absolute, not height-scaled (see _pull_quote_card).
    min_body_size = 16
    label_font = _load_font("dm_sans", label_size, weight="Bold")

    # Fit MYTH and FACT independently, then coerce both halves to the
    # smaller of the two chosen sizes so the card stays visually
    # balanced (same body font size top and bottom).
    myth_font, myth_lines = _fit_lines(
        myth, "dm_sans", "Bold", max_body_size, min_body_size, text_w, 3, draw
    )
    fact_font, fact_lines = _fit_lines(
        fact, "dm_sans", "Bold", max_body_size, min_body_size, text_w, 3, draw
    )
    if myth_font.size != fact_font.size:
        shared = min(myth_font.size, fact_font.size)
        myth_font, myth_lines = _fit_lines(
            myth, "dm_sans", "Bold", shared, min_body_size, text_w, 3, draw
        )
        fact_font, fact_lines = _fit_lines(
            fact, "dm_sans", "Bold", shared, min_body_size, text_w, 3, draw
        )
    body_font = myth_font  # alias; both are the same size post-coercion
    body_size = body_font.size

    body_line_h = int(body_size * 1.35)
    label_line_h = int(label_size * 1.7)
    gap = int(height * 0.03)

    myth_h = label_line_h + body_line_h * len(myth_lines)
    fact_h = label_line_h + body_line_h * len(fact_lines)
    content_h = myth_h + gap + fact_h
    card_h = content_h + 2 * pad

    card_x, card_y = _pick_card_xy(width, height, card_w, card_h, margin, face_boxes)

    draw.rectangle(
        [(card_x, card_y), (card_x + card_w, card_y + card_h)],
        fill=CARD_FILL,
    )

    y = card_y + pad
    draw.text((card_x + pad, y), "MYTH", font=label_font, fill=ACCENT)
    y += label_line_h
    for ln in myth_lines:
        draw.text((card_x + pad, y), ln, font=body_font, fill=TEXT)
        y += body_line_h

    div_y = y + gap // 2
    div_w = max(40, int(card_w * 0.3))
    div_h = max(2, int(height * 0.004))
    draw.rectangle(
        [(card_x + pad, div_y), (card_x + pad + div_w, div_y + div_h)],
        fill=ACCENT,
    )

    y = card_y + pad + myth_h + gap
    # We distinguish MYTH/FACT by position, not colour, on the card style.
    draw.text((card_x + pad, y), "FACT", font=label_font, fill=TEXT)
    y += label_line_h
    for ln in fact_lines:
        draw.text((card_x + pad, y), ln, font=body_font, fill=TEXT)
        y += body_line_h


# ---- clean style: text only, no panel, with stroke for contrast -------------

_CLEAN_MAX_WIDTH_RATIO = 0.42
_CLEAN_MARGIN_RATIO = 0.045


def _pull_quote_clean(
    draw: ImageDraw.ImageDraw, text: str, width: int, height: int
) -> None:
    margin = int(width * _CLEAN_MARGIN_RATIO)
    text_w = int(width * _CLEAN_MAX_WIDTH_RATIO)

    quote_size = max(32, int(height * 0.082))
    quote_font = _load_font("playfair", quote_size, weight="Bold")
    lines = _wrap(text, quote_font, text_w, draw)[:4]

    line_h = int(quote_size * 1.35)
    bar_h = max(5, int(height * 0.012))
    bar_w = max(60, int(text_w * 0.2))
    gap_after_bar = int(height * 0.028)

    mark_size = max(16, int(height * 0.032))
    mark = brand.mark()
    mark_font = _fit_mark(mark, mark_size, text_w, draw)
    gap_before_mark = int(height * 0.034)
    if not mark:
        gap_before_mark = mark_size = 0

    content_h = bar_h + gap_after_bar + line_h * len(lines) + gap_before_mark + mark_size
    top_y = (height - content_h) // 2

    y = top_y
    draw.rectangle([(margin, y), (margin + bar_w, y + bar_h)], fill=ACCENT)
    y += bar_h + gap_after_bar

    stroke_w = max(2, int(quote_size * 0.05))
    for ln in lines:
        draw.text(
            (margin, y), ln, font=quote_font,
            fill=TEXT,
            stroke_width=stroke_w, stroke_fill=CARD,
        )
        y += line_h

    y += gap_before_mark
    if mark:
        draw.text(
            (margin, y), mark, font=mark_font,
            fill=ACCENT,
            stroke_width=2, stroke_fill=CARD,
        )


def _myth_fact_clean(
    draw: ImageDraw.ImageDraw, myth: str, fact: str, width: int, height: int
) -> None:
    margin = int(width * _CLEAN_MARGIN_RATIO)
    text_w = int(width * _CLEAN_MAX_WIDTH_RATIO)

    label_size = max(18, int(height * 0.04))
    body_size = max(24, int(height * 0.06))
    label_font = _load_font("dm_sans", label_size, weight="Bold")
    body_font = _load_font("dm_sans", body_size, weight="Bold")

    myth_lines = _wrap(myth, body_font, text_w, draw)[:3]
    fact_lines = _wrap(fact, body_font, text_w, draw)[:3]

    body_line_h = int(body_size * 1.35)
    label_line_h = int(label_size * 1.7)
    gap = int(height * 0.035)

    myth_h = label_line_h + body_line_h * len(myth_lines)
    fact_h = label_line_h + body_line_h * len(fact_lines)
    content_h = myth_h + gap + fact_h
    top_y = (height - content_h) // 2

    body_stroke = max(2, int(body_size * 0.055))

    y = top_y
    draw.text(
        (margin, y), "MYTH", font=label_font,
        fill=ACCENT,
        stroke_width=2, stroke_fill=CARD,
    )
    y += label_line_h
    for ln in myth_lines:
        draw.text(
            (margin, y), ln, font=body_font,
            fill=TEXT,
            stroke_width=body_stroke, stroke_fill=CARD,
        )
        y += body_line_h

    y = top_y + myth_h + gap
    draw.text(
        (margin, y), "FACT", font=label_font,
        fill=ACCENT,
        stroke_width=2, stroke_fill=CARD,
    )
    y += label_line_h
    for ln in fact_lines:
        draw.text(
            (margin, y), ln, font=body_font,
            fill=TEXT,
            stroke_width=body_stroke, stroke_fill=CARD,
        )
        y += body_line_h
