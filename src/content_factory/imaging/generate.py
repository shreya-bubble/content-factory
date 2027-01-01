"""Draw Things local image generation client.

Calls the Draw Things HTTP API (A1111-compatible /sdapi/v1/txt2img endpoint)
running on localhost. Requires Draw Things app open with API Server enabled
and FLUX.1-schnell model loaded.

Returns the generated image as bytes + saves to a local directory.
"""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

import httpx

from ..settings import settings

# Local output directory for generated images
IMAGES_DIR = Path(settings.generated_images_path)

# Default generation parameters for FLUX.1-schnell on M3 Pro
DEFAULTS = {
    "steps": 4,  # schnell is distilled for 1-4 steps
    "cfg_scale": 1.0,  # schnell works best with low/no CFG
    "sampler_name": "Euler",
    "seed": -1,  # random
}

# Channel-specific image dimensions. The "_format" suffix variants override the
# base channel default — packet_ingestor passes "instagram_brand_carousel" for
# 4:5 portrait slides, "instagram_brand_reel" for 9:16 vertical Reels, etc.
DIMENSIONS = {
    "linkedin_brand": (1200, 627),  # LinkedIn recommended
    "linkedin_personal": (1200, 627),
    "x_personal": (1600, 900),  # X/Twitter card
    "substack_personal": (1200, 627),
    "instagram_brand": (1080, 1350),  # 4:5 portrait (feed default + carousel slides)
    "instagram_brand_carousel": (1080, 1350),
    "instagram_brand_reel": (1080, 1920),  # 9:16 vertical for Reels
    "instagram_brand_story": (1080, 1920),  # 9:16 vertical for Stories
    "linkedin_brand_carousel": (1080, 1350),  # LI PDF carousel slide
}


def generate_image(
    prompt: str,
    *,
    channel: str = "linkedin_brand",
    negative_prompt: str = "text, watermark, logo, blurry, low quality, deformed",
    draft_id: str = "",
    steps: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Generate an image via Draw Things local API.

    Returns dict with keys: image_path, image_bytes, width, height, seed, elapsed_s.
    Raises httpx.ConnectError if Draw Things isn't running.
    """
    width, height = DIMENSIONS.get(channel, (1200, 627))
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "steps": steps or DEFAULTS["steps"],
        "cfg_scale": DEFAULTS["cfg_scale"],
        "sampler_name": DEFAULTS["sampler_name"],
        "seed": seed if seed is not None else DEFAULTS["seed"],
    }

    api_url = settings.draw_things_api_url.rstrip("/")
    t0 = time.monotonic()

    with httpx.Client(timeout=120) as client:
        r = client.post(f"{api_url}/sdapi/v1/txt2img", json=payload)
        r.raise_for_status()

    elapsed = time.monotonic() - t0
    data = r.json()

    image_b64 = data["images"][0]
    image_bytes = base64.b64decode(image_b64)
    used_seed = data.get("parameters", {}).get("seed", -1)

    # Save to disk
    filename = f"{draft_id or 'img'}_{int(time.time())}.png"
    image_path = IMAGES_DIR / filename
    image_path.write_bytes(image_bytes)

    return {
        "image_path": str(image_path),
        "image_bytes": image_bytes,
        "width": width,
        "height": height,
        "seed": used_seed,
        "elapsed_s": round(elapsed, 2),
    }


def is_draw_things_available() -> bool:
    """Check if Draw Things API server is reachable."""
    try:
        api_url = settings.draw_things_api_url.rstrip("/")
        with httpx.Client(timeout=5) as client:
            r = client.get(f"{api_url}/sdapi/v1/sd-models")
            return r.status_code == 200
    except (httpx.ConnectError, httpx.TimeoutException):
        return False
