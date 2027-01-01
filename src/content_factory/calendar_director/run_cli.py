"""CLI entrypoint for the Calendar Director launchd job."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from content_factory.calendar_director.run import run_director

REPO = Path(__file__).resolve().parents[3]


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    # Anthropic + voyageai SDKs read keys from os.environ, so populate it
    # from .env before importing settings or constructing clients.
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
    from content_factory.settings import settings

    if settings.trends_director_dry_run:
        base = REPO / "state" / "calendar_director" / "dry_run"
        state_dir = base / "state"
        specs_dir = base / "specs"
        markdown_path = base / "CONTENT_CALENDAR_15_DAYS.md"
    else:
        state_dir = REPO / "state" / "calendar_director"
        specs_dir = REPO / "state" / "reel_autobuild" / "specs"
        markdown_path = REPO / "content_drafts" / "CONTENT_CALENDAR_15_DAYS.md"

    summary = run_director(
        state_dir=state_dir,
        specs_dir=specs_dir,
        markdown_path=markdown_path,
    )
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
