"""Google Gemini (Nano Banana) image generation client.

Uses the google-genai SDK to generate images via Gemini's native image
generation capability. Default model: gemini-2.0-flash-preview-image-generation
(free tier, ~500 images/day). Can be upgraded to Nano Banana 2
(gemini-3.1-flash-image) or Nano Banana Pro (gemini-3-pro-image) via
GEMINI_IMAGE_MODEL env var when moving to pay-as-you-go.

Returns the generated image as bytes + saves to a local directory.
"""

from __future__ import annotations

import base64
import logging
import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from ..settings import settings
from .ocr_guard import OCRResult, detect_text_in_card_zone

IMAGES_DIR = Path(settings.generated_images_path)

# Channel-specific image dimensions (aspect ratio hints for Gemini).
# The "_format" suffix variants are passed by packet_ingestor for IG carousels
# (4:5 portrait), Reels (9:16 vertical), Stories (9:16), and LI PDF carousels.
ASPECT_RATIOS = {
    "linkedin_brand": "16:9",
    "linkedin_personal": "16:9",
    "x_personal": "16:9",
    "substack_personal": "16:9",
    "instagram_brand": "4:5",
    "instagram_brand_carousel": "4:5",
    "instagram_brand_reel": "9:16",
    "instagram_brand_story": "9:16",
    "linkedin_brand_carousel": "4:5",
}

# Pixel dimensions for saved file metadata
DIMENSIONS = {
    "linkedin_brand": (1200, 627),
    "linkedin_personal": (1200, 627),
    "x_personal": (1600, 900),
    "substack_personal": (1200, 627),
    "instagram_brand": (1080, 1350),
    "instagram_brand_carousel": (1080, 1350),
    "instagram_brand_reel": (1080, 1920),
    "instagram_brand_story": (1080, 1920),
    "linkedin_brand_carousel": (1080, 1350),
}

log = logging.getLogger("cf.generate_gemini")


# Progressively stricter "no rendered text" negative prompts. Gemini's
# 2.0-flash-preview-image-generation model frequently bakes fake cards +
# captions into the left third of the image despite the baseline "avoid
# text" clause; escalating on retry often clears it up.
_ESCALATION_NEGATIVE_PROMPTS = [
    # Attempt 1: current baseline
    "text, watermark, logo, blurry, low quality, deformed",
    # Attempt 2: emphatic
    "ABSOLUTELY NO rendered text, no letters, no numbers, no words, "
    "no labels, no signs, no captions, no typography anywhere in the "
    "image. The left third must remain clean, textureless wash with "
    "no fake cards, papers, or notebooks.",
    # Attempt 3: maximum strictness
    "CRITICAL: this image will have a text overlay composited by our "
    "designer. Any text you render will conflict with ours. Empty wall, "
    "open space, or soft drapery only in the left third. NO writable "
    "surfaces of any kind, NO signage, NO printed materials.",
]


def _get_client() -> genai.Client:
    """Create a Gemini client with the configured API key."""
    api_key = settings.google_ai_api_key
    if not api_key:
        raise ValueError(
            "GOOGLE_AI_API_KEY not set. Get a free key at https://aistudio.google.com"
        )
    return genai.Client(api_key=api_key)


def generate_image_gemini(
    prompt: str,
    *,
    channel: str = "linkedin_brand",
    draft_id: str = "",
    negative_prompt: str = "text, watermark, logo, blurry, low quality, deformed",
) -> dict[str, Any]:
    """Generate an image via Gemini's native image generation.

    Returns dict with keys: image_path, image_bytes, width, height, elapsed_s, model.
    """
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    model = settings.gemini_image_model

    # Build the generation prompt — include negative constraints inline
    # since Gemini doesn't have a separate negative_prompt field.
    full_prompt = (
        f"{prompt}\n\n"
        f"Style: high quality, professional, editorial photography.\n"
        f"Avoid: {negative_prompt}"
    )

    client = _get_client()
    t0 = time.monotonic()

    response = client.models.generate_content(
        model=model,
        contents=full_prompt,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
        ),
    )

    elapsed = time.monotonic() - t0

    # Extract image from response. Gemini can return a candidate with
    # `content=None` or `parts=None` when the safety filter trips or the
    # model emits only a thinking trace. Treat every missing-layer case
    # as a RuntimeError so callers can retry / downgrade cleanly.
    candidates = response.candidates or []
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates. Prompt head: {prompt[:120]!r}")
    content = candidates[0].content
    parts = getattr(content, "parts", None) if content is not None else None
    if not parts:
        # Surface finish_reason + any safety ratings to help diagnose.
        finish = getattr(candidates[0], "finish_reason", None)
        safety = getattr(candidates[0], "safety_ratings", None)
        raise RuntimeError(
            "Gemini returned a candidate with no parts "
            f"(finish_reason={finish}, safety={safety}). "
            f"Prompt head: {prompt[:120]!r}"
        )

    image_bytes = None
    for part in parts:
        if getattr(part, "inline_data", None) is not None:
            image_bytes = part.inline_data.data
            break

    if image_bytes is None:
        text_part = next((getattr(p, "text", None) for p in parts), None)
        raise RuntimeError(
            f"Gemini returned no image (candidate had {len(parts)} non-image parts). "
            f"Text head: {(text_part or '')[:120]!r}"
        )

    width, height = DIMENSIONS.get(channel, (1200, 627))

    # Save to disk
    filename = f"{draft_id or 'img'}_{int(time.time())}.png"
    image_path = IMAGES_DIR / filename
    image_path.write_bytes(image_bytes)

    return {
        "image_path": str(image_path),
        "image_bytes": image_bytes,
        "width": width,
        "height": height,
        "elapsed_s": round(elapsed, 2),
        "model": model,
    }


def is_gemini_available() -> bool:
    """Check if Gemini image generation is configured and reachable."""
    if not settings.google_ai_api_key:
        return False
    try:
        client = _get_client()
        # Light check — list models to verify the key works
        client.models.get(model=settings.gemini_image_model)
        return True
    except Exception:
        return False


def generate_image_gemini_checked(
    prompt: str,
    *,
    channel: str = "linkedin_brand",
    draft_id: str = "",
    max_retries: int = 2,
) -> dict[str, Any]:
    """Generate an image with OCR-verified text absence in the card zone.

    Runs up to `max_retries + 1` attempts. Each attempt uses the
    corresponding entry from `_ESCALATION_NEGATIVE_PROMPTS` as its
    negative prompt (clamped to the last entry if max_retries exceeds
    the escalation list). After each attempt, detect_text_in_card_zone
    scans the left 45.5% of the image. First clean result wins.

    If all attempts have text, returns the one with the fewest detected
    characters and logs a WARNING. Pipeline does NOT block, shipping a
    slightly-contaminated image is better than skipping a slot.

    Returns the same dict as generate_image_gemini plus:
      - retries_used: int (0 = first attempt was clean or the only one)
      - final_has_text: bool
      - ocr_attempts: list[OCRResult] in order tried
    """
    attempts: list[tuple[dict, OCRResult]] = []
    total_attempts = max_retries + 1

    for i in range(total_attempts):
        neg_idx = min(i, len(_ESCALATION_NEGATIVE_PROMPTS) - 1)
        negative = _ESCALATION_NEGATIVE_PROMPTS[neg_idx]

        gen = generate_image_gemini(
            prompt,
            channel=channel,
            draft_id=draft_id,
            negative_prompt=negative,
        )
        ocr = detect_text_in_card_zone(gen["image_bytes"], aspect=channel)
        attempts.append((gen, ocr))

        if not ocr.has_text:
            gen["retries_used"] = i
            gen["final_has_text"] = False
            gen["ocr_attempts"] = [r for _, r in attempts]
            if i > 0:
                log.info(
                    "ocr_guard: clean on attempt %d/%d (draft_id=%s)",
                    i + 1,
                    total_attempts,
                    draft_id,
                )
            return gen

    best_idx = min(
        range(len(attempts)),
        key=lambda i: attempts[i][1].text_chars_found,
    )
    best_gen, best_ocr = attempts[best_idx]
    best_gen["retries_used"] = len(attempts) - 1
    best_gen["final_has_text"] = True
    best_gen["ocr_attempts"] = [r for _, r in attempts]

    log.warning(
        "ocr_guard: shipped draft_id=%s with %d chars of residual text "
        "in card zone after %d attempts (words=%r)",
        draft_id,
        best_ocr.text_chars_found,
        len(attempts),
        best_ocr.detected_words[:6],
    )
    return best_gen
