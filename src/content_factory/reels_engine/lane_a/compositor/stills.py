"""Stills (Banana + ken-burns) submodule of the v2 Compositor.

Generates one still image via Nano Banana (Gemini) at 9:16, then
animates it with a ffmpeg zoompan "ken burns" pass for the shot window.
The still is cached by sha256(prompt) on disk so re-renders across runs
of the same reel do not re-burn credits.

Shot.params schema for kind="stills":

    {
        "banana_prompt": "a wooden desk, soft morning light, ...",
        "still_png": "optional/preset/path.png",   # skip generation
        "direction": "in",    # one of: in, out, up, down, left, right
        "zoom_from": 1.0,
        "zoom_to": 1.12,
    }

Either `banana_prompt` or `still_png` must be present. `still_png` short-
circuits generation -- useful for testing and for reels that want a
photographed still.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from ..contracts import Shot, TimedAudio
from .ffmpeg import TARGET_FPS, TARGET_H, TARGET_W, run

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[5]
STILLS_CACHE = REPO / "state" / "reels_lane_a" / "stills_cache"


def _cache_key(prompt: str) -> str:
    norm = " ".join(prompt.split()).lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _generate_banana_still(prompt: str, out_png: Path) -> Path:
    """Call Nano Banana (Gemini) to produce a 9:16 still at `out_png`.

    Separated out so tests can monkey-patch this without hitting the API.
    """
    # Imported lazily: the google-genai SDK is heavy and not every run
    # needs stills (e.g. a typography-only reel).
    from ....imaging.generate_gemini import generate_image_gemini

    result = generate_image_gemini(
        prompt=prompt,
        channel="instagram_brand_reel",  # 9:16 preset
        draft_id=out_png.stem,
    )
    image_path = Path(result["image_path"])
    if image_path != out_png:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        out_png.write_bytes(image_path.read_bytes())
    return out_png


def _ensure_still(params: dict) -> Path:
    """Resolve the still PNG for a shot -- either a preset path or a
    cached Banana generation, generating on-demand if missing."""
    preset = params.get("still_png")
    if preset:
        p = Path(preset)
        if not p.exists():
            raise FileNotFoundError(f"preset still_png not found: {p}")
        return p

    prompt = params.get("banana_prompt")
    if not prompt:
        raise ValueError("stills shot needs 'banana_prompt' or 'still_png' in params")

    STILLS_CACHE.mkdir(parents=True, exist_ok=True)
    cached = STILLS_CACHE / f"{_cache_key(prompt)}.png"
    if cached.exists() and cached.stat().st_size > 0:
        log.info("[compositor.stills] cache hit %s", cached.name)
        return cached

    log.info("[compositor.stills] banana generate: %r", prompt[:80])
    return _generate_banana_still(prompt, cached)


def _ken_burns_vf(
    duration_s: float,
    direction: str,
    zoom_from: float,
    zoom_to: float,
) -> str:
    """ffmpeg zoompan filter for a ken-burns pan/zoom.

    `direction` controls translation across the frame: `in`/`out` are
    pure zooms; `up`/`down`/`left`/`right` add subtle panning at the
    target zoom.
    """
    frames = max(1, int(round(duration_s * TARGET_FPS)))
    # Interpolate zoom linearly over the frame range.
    zoom_expr = f"{zoom_from:.3f}+({zoom_to - zoom_from:.3f})*on/{frames}"

    if direction == "out":
        zoom_expr = f"{zoom_to:.3f}+({zoom_from - zoom_to:.3f})*on/{frames}"

    if direction in ("up", "down"):
        x_expr = "iw/2-(iw/zoom/2)"
        if direction == "up":
            y_expr = f"ih-(ih/zoom)-({frames - 1} - on)*((ih-(ih/zoom))/{frames})"
        else:
            y_expr = f"on*((ih-(ih/zoom))/{frames})"
    elif direction in ("left", "right"):
        y_expr = "ih/2-(ih/zoom/2)"
        if direction == "left":
            x_expr = f"iw-(iw/zoom)-({frames - 1} - on)*((iw-(iw/zoom))/{frames})"
        else:
            x_expr = f"on*((iw-(iw/zoom))/{frames})"
    else:
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"

    # zoompan upscales internally; wrap it so the output is always
    # TARGET_W x TARGET_H at TARGET_FPS.
    return (
        f"scale=iw*4:ih*4,"  # 4x pre-scale avoids zoompan's infamous jitter
        f"zoompan=z='{zoom_expr}':x='{x_expr}':y='{y_expr}':"
        f"d={frames}:s={TARGET_W}x{TARGET_H}:fps={TARGET_FPS},"
        f"setsar=1"
    )


def render_stills_shot(
    shot: Shot,
    timed_audio: TimedAudio,  # noqa: ARG001 -- audio muxed in final pass
    out_mp4: Path,
) -> Path:
    """Render one stills shot to `out_mp4`.

    Generates the still if needed (cached by prompt hash), then runs a
    zoompan ken-burns pass at TARGET_W x TARGET_H for the shot duration.
    """
    if shot.kind != "stills":
        raise ValueError(f"render_stills_shot: shot.kind={shot.kind!r}, expected 'stills'")

    duration = shot.end_s - shot.start_s
    if duration <= 0:
        raise ValueError(f"stills shot has non-positive duration: {duration}s")

    still = _ensure_still(shot.params)

    direction = str(shot.params.get("direction", "in"))
    zoom_from = float(shot.params.get("zoom_from", 1.0))
    zoom_to = float(shot.params.get("zoom_to", 1.12))

    vf = _ken_burns_vf(duration, direction, zoom_from, zoom_to)
    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-loop", "1", "-i", str(still), "-t", f"{duration:.3f}",
        "-an",
        "-vf", vf,
        "-r", str(TARGET_FPS),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
        str(out_mp4),
    ])
    return out_mp4
