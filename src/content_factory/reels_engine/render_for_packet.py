"""Calendar-driven Reel renderer — bridges packet blocks to Lane A.

Given a `ParsedBlock` for an Instagram video format (reel or video), build a `ReelBrief` from the block's
`### Script` + `### Scene` content and run the Lane A pipeline. Returns the
final MP4 path — the daily packet runner picks it up as a `MediaAsset` and
ships it through Cloudinary → Postiz → Instagram.

Cost note: each render is one ElevenLabs synth + one Hedra Avatar render +
one ffmpeg compose. Real $ per call. Use `dry_run=True` from the smoke test
path; production rendering happens once per published Reel.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from .. import brand
from ..publishing.packet_ingestor import ParsedBlock
from ..settings import settings
from .lane_a.brief import Keyframe, ReelBrief
from .lane_a.pipeline import run_lane_a
from .lane_a.script_cues import parse_script

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]

# Used if the packet block has no `### Scene`.
_DEFAULT_SCENE = (
    "A tidy, lived-in room as a soft, out-of-focus background. "
    "Soft daylight through a window. Quiet, grounded, real."
)

# A numbered daily series. Write "day 12" in the post's format and the video
# shows "Day 12" in the corner. Other reels show no number.
_DAY_NUMBER_RE = re.compile(r"\bday\s*#?\s*(\d+)\b", re.IGNORECASE)


@dataclass
class RenderedReel:
    """Result of rendering one Reel packet block."""
    block_index: int
    h2_line: str
    mp4_path: str | None
    skipped_reason: str | None = None


def render_packet_block(
    block: ParsedBlock,
    *,
    block_index: int,
    date_str: str,
    output_root: Path | None = None,
    dry_run: bool = False,
) -> RenderedReel:
    """Render the MP4 for one Reel packet block.

    Returns a `RenderedReel`. On any failure, `mp4_path` is None and
    `skipped_reason` carries the diagnostic so the daily runner can log it
    and ship the rest of the day's packet.

    `dry_run=True` builds the brief and validates fields but skips the
    paid pipeline call — used in smoke tests + CI.
    """
    if not block.script:
        return RenderedReel(
            block_index, block.h2_line, None,
            skipped_reason="no `### Script` block — drafter didn't emit one",
        )

    presenter = brand.presenter_picture()
    if not presenter.is_file():
        return RenderedReel(
            block_index, block.h2_line, None,
            skipped_reason=(
                f"no presenter picture at {presenter}. Add one there, or change "
                "presenter_picture in config/brand.yaml"
            ),
        )

    output_root = output_root or (REPO_ROOT / "state" / "reels_lane_a" / date_str)
    output_root.mkdir(parents=True, exist_ok=True)

    scene = (block.scene or _DEFAULT_SCENE).strip()
    day_number = _infer_day_number(block.h2_line)

    # Strip [B-ROLL: ...] / [PUNCH] markers out of the spoken script before
    # ElevenLabs sees it; the parser hands back a list of Cues whose
    # `clean_offset` is into the EL-fed text. The pipeline resolves each
    # cue's `time_s` once it knows the audio duration.
    clean_script, cues = parse_script(block.script.strip())

    brief = ReelBrief(
        day_number=day_number,
        date=date_str,
        character_anchor_images=[presenter],
        setup_description=scene,
        keyframes=[
            # Single 20s beat — Hedra animates from the still, so we don't
            # split the script into multiple keyframes. Duration is a soft
            # hint; Hedra reads the audio length as the source of truth.
            Keyframe(
                prompt=(
                    "Face-on medium close-up, eye-line to camera. Hands "
                    "relaxed, no props. Soft mouth-closed neutral pose. "
                    f"Background: {scene}"
                ),
                duration_s=20.0,
            ),
        ],
        script_text=clean_script,
        voice_direction="Warm, conversational, mid-paced.",
        output_dir=output_root,
        cues=cues,
    )

    log.info(
        "[render_for_packet] block=%d day=%d script=%d chars cues=%d dry_run=%s",
        block_index, day_number, len(brief.script_text), len(brief.cues), dry_run,
    )

    if dry_run:
        # Smoke-test path: validate the brief is well-formed, skip the paid
        # pipeline call. Returns a sentinel path so callers can verify the
        # wiring without burning credits.
        sentinel = output_root / f"block{block_index:02d}_dryrun.txt"
        sentinel.write_text(
            f"DRY RUN — would render {len(brief.script_text)}-char script "
            f"with day_number={day_number} into {output_root}\n\n"
            f"Script:\n{brief.script_text}\n\nScene:\n{scene}\n"
        )
        return RenderedReel(block_index, block.h2_line, str(sentinel))

    try:
        if settings.reels_orchestrator_v2_enabled:
            # Lazy import: orchestrator pulls in the full v2 skill chain,
            # which we don't want to load unless the flag is flipped.
            from .lane_a.orchestrator import run_v2
            mp4 = run_v2(brief, reply_count=None)
        else:
            mp4 = run_lane_a(brief, reply_count=None)
    except Exception as exc:
        log.exception("[render_for_packet] block %d render failed", block_index)
        return RenderedReel(
            block_index, block.h2_line, None,
            skipped_reason=f"render error: {exc}",
        )

    return RenderedReel(block_index, block.h2_line, str(mp4))


def _infer_day_number(h2_line: str) -> int:
    """The number in "day 12", or 0 if the post is not part of a series."""
    m = _DAY_NUMBER_RE.search(h2_line)
    return int(m.group(1)) if m else 0
