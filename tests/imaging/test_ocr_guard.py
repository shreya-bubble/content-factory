"""Tests for the Tesseract-backed text-detection guard used to reject
Gemini images that render fake text in the overlay card zone."""

from __future__ import annotations

import io

import pytest
from PIL import Image, ImageDraw, ImageFont

from content_factory.imaging.ocr_guard import (
    OCRResult,
    detect_text_in_card_zone,
)


def _canvas_bytes(size=(1080, 1350), fill=(220, 196, 190, 255)) -> bytes:
    img = Image.new("RGBA", size, fill).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _canvas_with_text(
    text: str,
    xy: tuple[int, int],
    size=(1080, 1350),
    font_size: int = 60,
) -> bytes:
    img = Image.new("RGB", size, (220, 196, 190))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf", font_size
        )
    except Exception:
        font = ImageFont.load_default()
    draw.text(xy, text, font=font, fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_flat_canvas_has_no_text():
    result = detect_text_in_card_zone(_canvas_bytes())
    assert isinstance(result, OCRResult)
    assert result.has_text is False
    assert result.text_chars_found == 0
    assert result.reason == ""


def test_left_zone_text_is_detected():
    bytes_ = _canvas_with_text("Hello World", (100, 600))
    result = detect_text_in_card_zone(bytes_)
    assert result.has_text is True
    assert result.text_chars_found >= len("Hello World") - 2
    detected_lower = [w.lower() for w in result.detected_words]
    assert any(w in detected_lower for w in ("hello", "world"))


def test_right_zone_text_is_ignored():
    bytes_ = _canvas_with_text("Hello World", (800, 600))
    result = detect_text_in_card_zone(bytes_)
    assert result.has_text is False
    assert result.text_chars_found == 0


def test_short_words_are_filtered():
    bytes_ = _canvas_with_text("AI", (100, 600))
    result = detect_text_in_card_zone(bytes_)
    assert result.has_text is False


def test_tesseract_unavailable_returns_safe_default(monkeypatch):
    """When pytesseract.image_to_data raises ImportError, return
    has_text=False with reason='tesseract_unavailable'."""
    import pytesseract as pt

    def _raise(*args, **kwargs):
        raise ImportError("tesseract not found on PATH")

    monkeypatch.setattr(pt, "image_to_data", _raise)
    result = detect_text_in_card_zone(_canvas_bytes())
    assert result.has_text is False
    assert result.reason == "tesseract_unavailable"


def test_ocr_exception_is_swallowed(monkeypatch):
    """Tesseract crashes must NOT block drafting."""
    import pytesseract as pt

    def _raise(*args, **kwargs):
        raise RuntimeError("simulated tesseract crash")

    monkeypatch.setattr(pt, "image_to_data", _raise)
    result = detect_text_in_card_zone(_canvas_bytes())
    assert result.has_text is False
    assert "ocr_error" in result.reason
