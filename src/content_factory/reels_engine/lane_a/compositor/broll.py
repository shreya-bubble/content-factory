"""B-roll (Nova Reel) submodule of the v2 Compositor.

Takes a Nova-generated 16:9 MP4 off disk and crops/scales it to the 9:16
target dim for the shot window. The Nova API call itself lives upstream
in `reels_engine.lane_a.broll` -- this module is strictly the post-Nova
fit-to-canvas pass.

Shot.params schema for kind="broll":

    {
        "nova_mp4": "path/to/nova.mp4",  # required; already rendered
        "prompt": "optional string",     # cosmetic; not used by encoder
    }
"""

from __future__ import annotations

from pathlib import Path

from ..contracts import Shot, TimedAudio
from .ffmpeg import TARGET_FPS, TARGET_H, TARGET_W, run


def render_broll_shot(
    shot: Shot,
    timed_audio: TimedAudio,  # noqa: ARG001 -- audio muxed in final pass
    out_mp4: Path,
) -> Path:
    """Render one B-roll shot to `out_mp4`.

    Nova outputs 6s at 16:9; we trim to the shot duration and center-crop
    after scaling to height so the subject stays in frame.
    """
    if shot.kind != "broll":
        raise ValueError(f"render_broll_shot: shot.kind={shot.kind!r}, expected 'broll'")

    duration = shot.end_s - shot.start_s
    if duration <= 0:
        raise ValueError(f"broll shot has non-positive duration: {duration}s")

    src = shot.params.get("nova_mp4")
    if not src:
        raise ValueError("broll shot missing 'nova_mp4' in params")
    src_path = Path(src)
    if not src_path.exists():
        raise FileNotFoundError(f"Nova source MP4 not found: {src_path}")

    vf = (
        f"scale=-2:{TARGET_H},"
        f"crop={TARGET_W}:{TARGET_H}:(iw-{TARGET_W})/2:0,"
        f"setsar=1"
    )
    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(src_path), "-t", f"{duration:.3f}",
        "-an",
        "-vf", vf,
        "-r", str(TARGET_FPS),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
        str(out_mp4),
    ])
    return out_mp4
