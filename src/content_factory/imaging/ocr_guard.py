"""Tesseract-backed OCR guard for generated images.

Gemini 2.0-flash-preview-image-generation sometimes bakes fake text or
card-like elements into the left third of an image even when asked not
to. That text collides with our real text card at composite
time. This module detects such text so callers can retry generation.

Degrades gracefully: if Tesseract isn't installed or OCR crashes,
detect_text_in_card_zone returns has_text=False so the pipeline
behaves exactly as it did pre-guard.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field

from PIL import Image

log = logging.getLogger("cf.ocr_guard")

# Left card zone = _CARD_WIDTH_RATIO (0.42) + _CARD_MARGIN_RATIO (0.035)
# as defined in imaging/overlay.py. Scanning this fraction of the image
# catches anything that would collide with the card at composite time.
CARD_ZONE_FRACTION = 0.455

# Tesseract-reported confidence is 0-100. Below this we treat a "word"
# as OCR noise (typical for texture in soft-focus photographs).
DEFAULT_CONFIDENCE_THRESHOLD = 40


@dataclass
class OCRResult:
    has_text: bool
    text_chars_found: int
    detected_words: list[str] = field(default_factory=list)
    reason: str = ""


def detect_text_in_card_zone(
    image_bytes: bytes,
    *,
    aspect: str = "portrait",
    min_word_len: int = 3,
    confidence_threshold: int = DEFAULT_CONFIDENCE_THRESHOLD,
) -> OCRResult:
    """Scan the left card zone of a PNG/JPEG image for rendered text.

    Crops the left CARD_ZONE_FRACTION of the image, runs Tesseract,
    returns an OCRResult. `aspect` is accepted for future use but
    currently doesn't change behavior.
    """
    try:
        import pytesseract
    except ImportError:
        log.warning("pytesseract not installed; skipping OCR guard")
        return OCRResult(
            has_text=False,
            text_chars_found=0,
            reason="tesseract_unavailable",
        )

    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        log.warning("could not open image bytes for OCR: %s", exc)
        return OCRResult(
            has_text=False,
            text_chars_found=0,
            reason=f"image_open_error: {exc}",
        )

    width, height = img.size
    zone_w = int(width * CARD_ZONE_FRACTION)
    crop = img.crop((0, 0, zone_w, height))

    try:
        data = pytesseract.image_to_data(
            crop, output_type=pytesseract.Output.DICT
        )
    except ImportError as exc:
        log.warning("tesseract binary unavailable: %s", exc)
        return OCRResult(
            has_text=False,
            text_chars_found=0,
            reason="tesseract_unavailable",
        )
    except Exception as exc:
        log.warning("OCR failed on generated image: %s", exc)
        return OCRResult(
            has_text=False,
            text_chars_found=0,
            reason=f"ocr_error: {exc}",
        )

    detected: list[str] = []
    for word, conf_str in zip(
        data.get("text", []), data.get("conf", [])
    ):
        word = (word or "").strip()
        if len(word) < min_word_len:
            continue
        try:
            conf = int(conf_str)
        except (TypeError, ValueError):
            continue
        if conf < confidence_threshold:
            continue
        detected.append(word)

    chars = sum(len(w) for w in detected)
    return OCRResult(
        has_text=chars > 0,
        text_chars_found=chars,
        detected_words=detected,
    )
