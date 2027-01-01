"""Eyeball the overlay text-fit behavior on a blank canvas.

Renders `_pull_quote_card` + `_pull_quote_clean` onto a 1080x1350 blank image
for the given headline. Writes the results to /tmp/ and opens them in
Preview.app (macOS). No Gemini calls, no pipeline, <1s per run.

Usage:
    uv run python scripts/preview_overlay_fit.py
    uv run python scripts/preview_overlay_fit.py --text "Your headline here"

Workflow: run BEFORE a change as a baseline, apply the change, run AFTER
to visually diff.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from PIL import Image

from content_factory.imaging.overlay import compose_overlay


DEFAULTS = [
    "Misunderstandings aren't a personality flaw, they're a process",
    "Most advice treats symptoms, not the counterproductive habit underneath",
]

# Plain solid canvas, no subject, so overflow is visually obvious
# (any text or card geometry outside the card shows up against a flat bg).
CANVAS_SIZE = (1080, 1350)
CANVAS_FILL = (220, 196, 190, 255)


def _render(text: str, style: str, out_path: Path) -> Path:
    Image.new("RGBA", CANVAS_SIZE, CANVAS_FILL).save(out_path)
    result = compose_overlay(
        str(out_path),
        {"template": "pull_quote", "pull_quote": text},
        style=style,
    )
    if not result:
        raise SystemExit(f"compose_overlay returned None for style={style}")
    return Path(result)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--text",
        default=DEFAULTS[0],
        help=f"Headline to render (default: {DEFAULTS[0]!r})",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Skip auto-opening in Preview.app",
    )
    args = parser.parse_args()

    card_base = Path("/tmp/overlay_preview_card_base.png")
    clean_base = Path("/tmp/overlay_preview_clean_base.png")

    card_out = _render(args.text, "card", card_base)
    clean_out = _render(args.text, "clean", clean_base)

    print(f"card:  {card_out}")
    print(f"clean: {clean_out}")

    if not args.no_open and sys.platform == "darwin":
        subprocess.run(["open", str(card_out), str(clean_out)], check=False)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
