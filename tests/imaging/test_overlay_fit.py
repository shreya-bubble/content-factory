"""Tests for overlay auto-fit: shrink-to-fit + character-break fallback."""

from __future__ import annotations

from PIL import Image, ImageDraw

from content_factory.imaging.overlay import (
    _fit_lines,
    _wrap_hard,
    _load_font,
)


def _draw(size=(1080, 1350)):
    img = Image.new("RGBA", size, (255, 255, 255, 255))
    return ImageDraw.Draw(img)


def test_wrap_hard_breaks_long_token():
    """A token wider than max_width is character-broken so no line overflows."""
    draw = _draw()
    font = _load_font("playfair", 40, weight="Bold")
    text_w = 200  # narrow enough that "supercalifragilistic..." can't fit
    lines = _wrap_hard(
        "supercalifragilisticexpialidocious", font, text_w, draw
    )
    assert len(lines) >= 2, "long token should split into multiple lines"
    for ln in lines:
        assert draw.textlength(ln, font=font) <= text_w, (
            f"line {ln!r} exceeds text_w={text_w}"
        )


def test_wrap_hard_preserves_normal_words():
    """Normal words aren't character-broken when they already fit."""
    draw = _draw()
    font = _load_font("playfair", 40, weight="Bold")
    text_w = 1000
    lines = _wrap_hard("hello world this fits fine", font, text_w, draw)
    assert lines == ["hello world this fits fine"]


def test_fit_lines_shrinks_when_needed():
    """When max_font_size is too big to fit, _fit_lines drops to a smaller size."""
    draw = _draw()
    text = "Hyperinsulinaemia isn't a character flaw, it's a mechanism"
    # Card-ish text width on a 1080-wide image with default card ratios.
    text_w = int(1080 * 0.34 * (1 - 2 * 0.09))
    font, lines = _fit_lines(
        text, "playfair", "Bold", 70, 22, text_w, 7, draw
    )
    assert font.size < 70, "expected shrink from max"
    assert font.size >= 22, "should not go below floor"
    for ln in lines:
        assert draw.textlength(ln, font=font) <= text_w


def test_fit_lines_keeps_max_when_fits():
    """Short text should render at the max font size (no shrink)."""
    draw = _draw()
    text_w = 800  # plenty wide
    font, lines = _fit_lines(
        "Hi", "playfair", "Bold", 70, 22, text_w, 7, draw
    )
    assert font.size == 70
    assert lines == ["Hi"]
