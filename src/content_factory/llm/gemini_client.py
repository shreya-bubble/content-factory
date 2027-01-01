"""Gemini multimodal client — purpose-built for the reference-reels analyzer.

We use Gemini 2.5 Flash because it natively processes video at 1 fps with
synced audio in a single call, which matters for the cut-rhythm and
on-screen-text-style fields of `visual_signature`. Frame-sampling alternatives
(Claude with stills) lose motion; raw API cost is also lower for video.

Bedrock-Claude remains the factory's primary LLM. This module exists *only*
because Bedrock doesn't surface a native video modality.
"""

from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from ..settings import settings


def _wait_for_active(client: genai.Client, file_name: str, deadline: float) -> Any:
    """Poll the Gemini Files API until the upload becomes ACTIVE.

    Video uploads transition PROCESSING → ACTIVE asynchronously; calling
    generate_content during PROCESSING returns FAILED_PRECONDITION.
    """
    while True:
        f = client.files.get(name=file_name)
        state = getattr(f.state, "name", str(f.state))
        if state == "ACTIVE":
            return f
        if state == "FAILED":
            raise RuntimeError(f"Gemini file processing FAILED for {file_name}")
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"Gemini file {file_name} did not become ACTIVE before deadline "
                f"(last state: {state})"
            )
        time.sleep(2)


@lru_cache(maxsize=1)
def _client() -> genai.Client:
    if not settings.google_ai_api_key:
        raise RuntimeError(
            "GOOGLE_AI_API_KEY is not set. Reference-reels ingestion will fail "
            "until this is configured. (Same credential the Banana 2 image path "
            "already uses.)"
        )
    return genai.Client(api_key=settings.google_ai_api_key)


def analyze_video_file(
    mp4_path: Path,
    *,
    prompt: str,
    response_schema: dict[str, Any] | None = None,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Single multimodal call against a local MP4. Returns a parsed JSON dict.

    The prompt instructs Gemini to return JSON; we re-parse the response text
    here and surface a clean dict to callers.

    The 10-minute default timeout is intentional: Gemini analyses video at
    1 fps with synced audio, and a 30-60s reel under analytical load can
    take 90-180s to come back. The 180s default we tried first timed out
    in the wild on 8MB clips. If you're feeding clips longer than ~2 min,
    bump it further.
    """
    client = _client()

    # Gemini's File API accepts the MP4 directly; under ~20MB inline-base64
    # also works but the Files API is more reliable for clips up to 2 minutes.
    uploaded = client.files.upload(file=str(mp4_path))
    deadline = time.monotonic() + max(timeout_s, 120.0)
    uploaded = _wait_for_active(client, uploaded.name, deadline)

    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=response_schema,
        # HttpOptions.timeout is in MILLISECONDS, not seconds. Passing
        # `int(timeout_s)` directly gave us a 600-millisecond deadline that
        # the API rejected with "Manually set deadline 1s is too short."
        http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
    )

    resp = client.models.generate_content(
        model=settings.gemini_model,
        contents=[uploaded, prompt],
        config=config,
    )
    text = resp.text or "{}"
    return json.loads(text)
