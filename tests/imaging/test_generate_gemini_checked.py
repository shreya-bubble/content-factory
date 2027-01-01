"""Tests for the OCR-guarded Gemini retry wrapper."""

from __future__ import annotations

import io
import logging
from unittest.mock import MagicMock

import pytest
from PIL import Image

from content_factory.imaging.ocr_guard import OCRResult


def _flat_bytes() -> bytes:
    img = Image.new("RGB", (1080, 1350), (220, 196, 190))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _fake_gen_result(image_bytes: bytes, draft_id: str = "test") -> dict:
    return {
        "image_path": f"/tmp/_fake_{draft_id}.png",
        "image_bytes": image_bytes,
        "width": 1080,
        "height": 1350,
        "elapsed_s": 0.01,
        "model": "gemini-test",
    }


def test_first_attempt_clean_returns_immediately(monkeypatch, tmp_path):
    """When the first generation is text-free, no retries happen."""
    from content_factory.imaging import generate_gemini as gg

    calls = []

    def fake_generate(prompt, *, channel, draft_id, negative_prompt):
        calls.append({"prompt": prompt, "negative": negative_prompt})
        out = tmp_path / f"{draft_id}_{len(calls)}.png"
        out.write_bytes(_flat_bytes())
        r = _fake_gen_result(_flat_bytes(), draft_id)
        r["image_path"] = str(out)
        return r

    def fake_ocr(image_bytes, **kwargs):
        return OCRResult(has_text=False, text_chars_found=0)

    monkeypatch.setattr(gg, "generate_image_gemini", fake_generate)
    monkeypatch.setattr(gg, "detect_text_in_card_zone", fake_ocr)

    result = gg.generate_image_gemini_checked(
        "a calm editorial photograph",
        channel="instagram_brand_carousel",
        draft_id="t1",
    )
    assert result["retries_used"] == 0
    assert result["final_has_text"] is False
    assert len(result["ocr_attempts"]) == 1
    assert len(calls) == 1
    assert "blurry" in calls[0]["negative"]


def test_second_attempt_clean_uses_escalation(monkeypatch, tmp_path):
    """First OCR flags text, second returns clean; wrapper uses retry."""
    from content_factory.imaging import generate_gemini as gg

    calls = []

    def fake_generate(prompt, *, channel, draft_id, negative_prompt):
        calls.append({"negative": negative_prompt})
        out = tmp_path / f"{draft_id}_{len(calls)}.png"
        out.write_bytes(_flat_bytes())
        r = _fake_gen_result(_flat_bytes(), draft_id)
        r["image_path"] = str(out)
        return r

    ocr_returns = iter(
        [
            OCRResult(has_text=True, text_chars_found=25, detected_words=["fake"]),
            OCRResult(has_text=False, text_chars_found=0),
        ]
    )

    def fake_ocr(image_bytes, **kwargs):
        return next(ocr_returns)

    monkeypatch.setattr(gg, "generate_image_gemini", fake_generate)
    monkeypatch.setattr(gg, "detect_text_in_card_zone", fake_ocr)

    result = gg.generate_image_gemini_checked(
        "prompt",
        channel="instagram_brand_carousel",
        draft_id="t2",
    )
    assert result["retries_used"] == 1
    assert result["final_has_text"] is False
    assert len(calls) == 2
    assert "ABSOLUTELY NO" in calls[1]["negative"]


def test_all_attempts_fail_returns_minimum_chars(monkeypatch, tmp_path, caplog):
    """If every attempt has text, return the fewest-char attempt + log."""
    from content_factory.imaging import generate_gemini as gg

    results = [
        _fake_gen_result(_flat_bytes(), f"r{i}") for i in range(3)
    ]
    for i, r in enumerate(results):
        out = tmp_path / f"attempt_{i}.png"
        out.write_bytes(_flat_bytes())
        r["image_path"] = str(out)

    iter_results = iter(results)

    def fake_generate(prompt, *, channel, draft_id, negative_prompt):
        return next(iter_results)

    ocr_returns = iter(
        [
            OCRResult(has_text=True, text_chars_found=50, detected_words=["a"]),
            OCRResult(has_text=True, text_chars_found=10, detected_words=["b"]),
            OCRResult(has_text=True, text_chars_found=20, detected_words=["c"]),
        ]
    )

    def fake_ocr(image_bytes, **kwargs):
        return next(ocr_returns)

    monkeypatch.setattr(gg, "generate_image_gemini", fake_generate)
    monkeypatch.setattr(gg, "detect_text_in_card_zone", fake_ocr)

    caplog.set_level(logging.WARNING, logger="cf.generate_gemini")
    result = gg.generate_image_gemini_checked(
        "prompt",
        channel="instagram_brand_carousel",
        draft_id="t3",
    )
    assert result["retries_used"] == 2
    assert result["final_has_text"] is True
    assert result["image_path"] == results[1]["image_path"]
    assert any(
        "10" in rec.message
        for rec in caplog.records
        if rec.levelname == "WARNING"
    )


def test_respects_max_retries_parameter(monkeypatch, tmp_path):
    """max_retries=0 means exactly 1 attempt (no retries)."""
    from content_factory.imaging import generate_gemini as gg

    calls = []

    def fake_generate(prompt, *, channel, draft_id, negative_prompt):
        calls.append(negative_prompt)
        out = tmp_path / f"{draft_id}_{len(calls)}.png"
        out.write_bytes(_flat_bytes())
        r = _fake_gen_result(_flat_bytes(), draft_id)
        r["image_path"] = str(out)
        return r

    def fake_ocr(image_bytes, **kwargs):
        return OCRResult(has_text=True, text_chars_found=5)

    monkeypatch.setattr(gg, "generate_image_gemini", fake_generate)
    monkeypatch.setattr(gg, "detect_text_in_card_zone", fake_ocr)

    result = gg.generate_image_gemini_checked(
        "prompt",
        channel="instagram_brand_carousel",
        draft_id="t4",
        max_retries=0,
    )
    assert result["retries_used"] == 0
    assert result["final_has_text"] is True
    assert len(calls) == 1
