"""the presenter (Hedra talking-head) submodule of the v2 Compositor.

Takes a pre-rendered Hedra MP4 and slices it to a shot window, optionally
applying a static zoom (for PUNCH beats). Audio is dropped per-segment --
the Compositor orchestrator muxes the joined beat WAV in a single pass
at the end, so no cuts introduce micro-gaps in the VO.

For Stage 2 the Hedra render itself remains on-demand (one keyframe +
the joined beat WAVs form the input). That render happens upstream --
orchestrator.py still drives the Hedra API call -- and the produced MP4
becomes the `hedra_mp4` input here. This module is strictly post-Hedra.

Shot.params schema for kind="presenter":

    {
        "hedra_mp4": "path/to/hedra.mp4",   # required
        "zoom": 1.0,                         # optional; 1.12 on PUNCH
    }
"""

from __future__ import annotations

from pathlib import Path

from ..contracts import Shot, TimedAudio
from .ffmpeg import TARGET_FPS, TARGET_H, TARGET_W, run


def render_presenter_shot(
    shot: Shot,
    timed_audio: TimedAudio,  # noqa: ARG001 -- audio is muxed in final pass
    out_mp4: Path,
) -> Path:
    """Render one the presenter talking-head slice to `out_mp4`.

    `shot.start_s` / `shot.end_s` are WALL-CLOCK offsets into the joined
    beat audio, i.e. identical to offsets into the Hedra MP4 (Hedra
    lip-synced to the same joined WAV upstream).
    """
    if shot.kind != "presenter":
        raise ValueError(f"render_presenter_shot: shot.kind={shot.kind!r}, expected 'presenter'")

    duration = shot.end_s - shot.start_s
    if duration <= 0:
        raise ValueError(f"presenter shot has non-positive duration: {duration}s")

    src = shot.params.get("hedra_mp4")
    if not src:
        raise ValueError("presenter shot missing 'hedra_mp4' in params")
    src_path = Path(src)
    if not src_path.exists():
        raise FileNotFoundError(f"Hedra source MP4 not found: {src_path}")

    zoom = float(shot.params.get("zoom", 1.0))

    vf = (
        f"scale={TARGET_W}:{TARGET_H}:force_original_aspect_ratio=decrease,"
        f"pad={TARGET_W}:{TARGET_H}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    )
    if zoom > 1.001:
        zw = int(TARGET_W / zoom) // 2 * 2
        zh = int(TARGET_H / zoom) // 2 * 2
        vf += f",crop={zw}:{zh}:(iw-{zw})/2:(ih-{zh})/2,scale={TARGET_W}:{TARGET_H}"

    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{shot.start_s:.3f}", "-i", str(src_path), "-t", f"{duration:.3f}",
        "-an",
        "-vf", vf,
        "-r", str(TARGET_FPS),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
        str(out_mp4),
    ])
    return out_mp4
