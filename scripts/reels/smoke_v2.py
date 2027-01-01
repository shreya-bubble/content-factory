"""End-to-end v2 orchestrator smoke.

Two modes let us exercise the full chain without burning Hedra credits:

  --mode typography-only
      Beats restricted to role="typography". Costs: Claude Opus (~$0.05)
      + ElevenLabs per-beat synth (~$0.08) + AWS Transcribe (~$0) +
      Gemini Pro per-beat critique (~$0.20). Nothing else.

  --mode mixed
      Beats restricted to {typography, stills, broll}. Adds: Banana
      stills (~$0.05 shared) + Nova Reel B-roll (~$0.40-0.90 depending
      on how many broll beats land). Still no Hedra.

Files land at:

    state/reels_lane_a/<YYYY-MM-DD>/day<NNN>/

with the full contract tree (beats.json, timed_audio.json, shots.json,
critique.json, retries.json) + renders/ + final/dayNNN.mp4.

Usage:

    PATH="/opt/homebrew/opt/ffmpeg-full/bin:$PATH" \\
        .venv/bin/python scripts/reels/smoke_v2.py --mode typography-only \\
        --day 101
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from content_factory import brand
from content_factory.reels_engine.lane_a.brief import Keyframe, ReelBrief
from content_factory.reels_engine.lane_a.orchestrator import run_v2

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]

_PROMPT_BY_MODE = {
    "typography-only": ["typography"],
    "mixed": ["typography", "stills", "broll"],
}


def _smoke_brief(day_number: int, date_str: str, output_dir: Path) -> ReelBrief:
    """A short, neutral test script."""
    return ReelBrief(
        day_number=day_number,
        date=date_str,
        character_anchor_images=[brand.presenter_picture()],
        setup_description=(
            "A tidy desk by a window, soft morning light. No speaker visible: "
            "the frame carries the message."
        ),
        keyframes=[Keyframe(prompt="n/a for non-presenter reel", duration_s=20.0)],
        script_text=(
            "Most people plan their week on Monday morning. Here is why that "
            "is too late. By Monday, other people have already filled your "
            "calendar. Plan on Friday instead. It takes ten minutes, and you "
            "start the week knowing your three most important jobs. Try it "
            "once, and tell us how it went."
        ),
        voice_direction=(
            "Warm, conversational, mid-paced. Slight smile on the CTA."
        ),
        output_dir=output_dir,
    )


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    ap = argparse.ArgumentParser(description="v2 orchestrator smoke (no Hedra)")
    ap.add_argument(
        "--mode", choices=sorted(_PROMPT_BY_MODE), default="typography-only",
        help="typography-only (cheapest) or mixed (adds stills+broll).",
    )
    ap.add_argument(
        "--day", type=int, default=101,
        help="day_number for the artifact tree (default 101).",
    )
    ap.add_argument(
        "--date", default=None,
        help="Artifact date folder (default: today YYYY-MM-DD).",
    )
    ap.add_argument(
        "--output-root",
        default=str(REPO / "state" / "reels_lane_a"),
        help="Root for the per-date artifact tree.",
    )
    args = ap.parse_args()

    from datetime import date
    date_str = args.date or date.today().isoformat()
    output_dir = Path(args.output_root)
    allowed_roles = _PROMPT_BY_MODE[args.mode]

    brief = _smoke_brief(args.day, date_str, output_dir)
    log.info(
        "[smoke_v2] mode=%s day=%d date=%s allowed_roles=%s",
        args.mode, args.day, date_str, allowed_roles,
    )

    try:
        final = run_v2(brief, allowed_roles=allowed_roles)
    except Exception as exc:
        log.exception("[smoke_v2] run_v2 raised: %s", exc)
        return 1

    print()
    print(f"=== v2 smoke done ===")
    print(f"mode:         {args.mode}")
    print(f"final mp4:    {final}")
    print(f"artifact dir: {brief.artifact_dir}")
    critique = brief.artifact_dir / "critique.json"
    if critique.exists():
        import json
        grade = json.loads(critique.read_text()).get("overall_grade")
        print(f"overall_grade: {grade}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
