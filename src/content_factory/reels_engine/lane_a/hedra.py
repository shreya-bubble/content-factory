"""Hedra Avatar render — image + audio -> talking-head MP4.

Replaces the Kling+Wav2Lip+ffmpeg-compose path that the bake-off proved
unviable for Reels-quality lip-sync. Hedra Avatar handles body motion,
mouth-to-audio sync, scene preservation, and natural micro-expressions
in a single render. We hand it the Banana 2 keyframe (locked presenter
+ scene-specific background) and the ElevenLabs WAV; it returns a
finished MP4 at audio length, full HD-ish (720p), 9:16.

Multi-character note: Hedra takes ONE image + ONE audio per generation.
Conversation-style Reels (two people talking) compose two
separate Hedra renders downstream, not one render with two characters.

Provider note: Hedra Omnia (model_id ab372b...c2542465f712) caps at 8s
per the published guide and is meant for motion-heavy / cinematic full
body. Hedra Avatar (model_id 26f0fc66...3df99bc8) is the talking-head
engine with no 8s ceiling. Default config uses Avatar.

Idempotent on `<output_dir>/hedra/day{NNN}.mp4`.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import requests

from ...settings import settings
from .brief import ReelBrief

log = logging.getLogger(__name__)

API_BASE = "https://api.hedra.com"


class _HedraError(RuntimeError):
    """Raised on any unrecoverable Hedra API failure."""


def _headers(*, json_body: bool = False) -> dict[str, str]:
    if not settings.hedra_api_key:
        raise _HedraError("HEDRA_API_KEY not set; talking-head render impossible.")
    h = {"X-API-Key": settings.hedra_api_key}
    if json_body:
        h["Content-Type"] = "application/json"
    return h


def _create_asset(name: str, asset_type: str) -> str:
    r = requests.post(
        f"{API_BASE}/web-app/public/assets",
        headers=_headers(json_body=True),
        json={"name": name, "type": asset_type},
        timeout=30,
    )
    r.raise_for_status()
    aid = r.json().get("id")
    if not aid:
        raise _HedraError(f"create_asset returned no id: {r.text[:300]}")
    return aid


def _upload_asset(asset_id: str, path: Path) -> None:
    with path.open("rb") as fh:
        files = {"file": (path.name, fh, "application/octet-stream")}
        r = requests.post(
            f"{API_BASE}/web-app/public/assets/{asset_id}/upload",
            headers=_headers(),
            files=files,
            timeout=300,
        )
    r.raise_for_status()


def _submit(image_id: str, audio_id: str, *, prompt: str) -> str:
    body = {
        "type": "video",
        "ai_model_id": settings.hedra_model_id,
        "start_keyframe_id": image_id,
        "audio_id": audio_id,
        "generated_video_inputs": {
            "text_prompt": prompt,
            "aspect_ratio": settings.hedra_aspect_ratio,
            "resolution": settings.hedra_resolution,
        },
    }
    r = requests.post(
        f"{API_BASE}/web-app/public/generations",
        headers=_headers(json_body=True),
        json=body,
        timeout=60,
    )
    r.raise_for_status()
    j = r.json()
    gid = j.get("id") or j.get("generation_id")
    if not gid:
        raise _HedraError(f"submit returned no generation id: {r.text[:300]}")
    return gid


def _poll(gen_id: str, *, deadline_s: float = 600.0) -> dict:
    """Poll until terminal. Avatar takes ~3-5min for 15-20s output."""
    end = time.time() + deadline_s
    last = ""
    while time.time() < end:
        r = requests.get(
            f"{API_BASE}/web-app/public/generations/{gen_id}/status",
            headers=_headers(),
            timeout=30,
        )
        r.raise_for_status()
        j = r.json()
        state = (j.get("status") or "").lower()
        if state != last:
            log.info("[lane_a.hedra] status=%s progress=%s", state, j.get("progress"))
            last = state
        if state in ("complete", "completed", "succeeded", "success"):
            return j
        if state in ("failed", "error", "errored", "cancelled", "canceled"):
            raise _HedraError(f"generation failed: {j.get('error_message') or j}")
        time.sleep(5)
    raise _HedraError(f"generation {gen_id} timed out after {deadline_s:.0f}s")


def _download(url: str, target: Path, *, attempts: int = 3) -> None:
    """Download Hedra's finalized MP4. Hedra's S3 occasionally stalls
    mid-stream after a successful generation (read-timeout in the chunk
    loop), so we retry with backoff before giving up."""
    target.parent.mkdir(parents=True, exist_ok=True)
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            with requests.get(url, stream=True, timeout=(10, 60)) as r:
                r.raise_for_status()
                with target.open("wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            fh.write(chunk)
            return
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
            last_exc = exc
            log.warning(
                "[lane_a.hedra] download attempt %d/%d failed: %s",
                attempt, attempts, exc,
            )
            target.unlink(missing_ok=True)
            if attempt < attempts:
                time.sleep(5 * attempt)
    raise _HedraError(f"download failed after {attempts} attempts: {last_exc}")


def _scene_prompt(brief: ReelBrief) -> str:
    """Build the Hedra scene/style prompt from the brief.

    Hedra's text_prompt steers scene rendering and motion intensity.
    Bake-off finding (v6 vs v5): rich/long scene descriptions and
    ambiguous emotional cues both push Hedra toward over-acting (large
    head movements, exaggerated expressions). We keep the prompt short,
    repeat anti-motion language, and let the input image carry the
    scene rather than re-describing it in text.
    """
    return (
        f"{brief.setup_description.strip()} "
        "Delivery: calm, grounded, conversational, with a warm gentle "
        "smile — most visible in the eyes and "
        "mouth corners, never a wide grin. Minimal head motion. Subtle "
        "micro-expressions only — no large facial movements, no "
        "exaggerated gestures, no theatrical motion. Body and posture "
        "remain still. Eyes stay soft and steady on camera, friendly "
        "and present. 9:16 vertical."
    ).strip()


def render_talking_head(
    brief: ReelBrief,
    keyframe_image: Path,
    audio: Path,
) -> Path:
    """Hand Hedra the keyframe + audio; return the path to the finished MP4.

    Idempotent: if `<output_dir>/hedra/day{NNN}.mp4` exists with size > 0,
    we skip the Hedra round-trip (expensive in credits + time). Delete
    the file to force a re-render.
    """
    out_dir = brief.output_dir / "hedra"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"day{brief.day_number:03d}.mp4"
    if target.exists() and target.stat().st_size > 0:
        log.info("[lane_a.hedra] skip (exists): %s", target.name)
        return target

    if not keyframe_image.exists():
        raise _HedraError(f"keyframe missing: {keyframe_image}")
    if not audio.exists():
        raise _HedraError(f"audio missing: {audio}")

    log.info("[lane_a.hedra] uploading assets")
    img_id = _create_asset(keyframe_image.name, "image")
    _upload_asset(img_id, keyframe_image)
    aud_id = _create_asset(audio.name, "audio")
    _upload_asset(aud_id, audio)

    log.info("[lane_a.hedra] submitting generation (model=%s)",
             settings.hedra_model_id[:8])
    t0 = time.monotonic()
    gen_id = _submit(img_id, aud_id, prompt=_scene_prompt(brief))
    final = _poll(gen_id)
    elapsed = time.monotonic() - t0

    url = final.get("url") or final.get("download_url")
    if not url:
        raise _HedraError(f"no download url in finished payload: {final}")
    _download(url, target)
    log.info("[lane_a.hedra] wrote %s in %.1fs (%.1fMB)",
             target.name, elapsed, target.stat().st_size / 1e6)
    return target
