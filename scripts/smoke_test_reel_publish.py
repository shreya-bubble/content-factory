"""Smoke-test IG Reel publishing through Postiz.

Schedules a tiny vertical video to your Instagram account ~15 min out, prints the
provider_post_id and the exact ISO time. You then:
  1. Open the Postiz and confirm the queued post is classified
     as a Reel (not a feed post) with the Cloudinary video URL.
  2. Cancel before the schedule fires:
       python scripts/smoke_test_reel_publish.py cancel <provider_post_id>

Nothing reaches Instagram unless you let the timer run out.

Usage:
    python scripts/smoke_test_reel_publish.py schedule
    python scripts/smoke_test_reel_publish.py cancel <id>
"""
from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta

from content_factory.publishing.base import MediaAsset
from content_factory.publishing.postiz import PostizProvider

SMOKE_VIDEO = "state/reels_lane_a/_smoke/overlay_test.mp4"
LEAD_MINUTES = 15


def schedule() -> None:
    provider = PostizProvider()
    if not provider.supports_channel("instagram_brand"):
        sys.exit("instagram_brand channel id not configured in settings")

    when = datetime.now(UTC) + timedelta(minutes=LEAD_MINUTES)
    media = [MediaAsset(path=SMOKE_VIDEO, kind="video", alt_text="smoke test")]
    body = "internal smoke test, ignore — will be cancelled before this fires"

    print(f"scheduling Reel smoke test for {when.isoformat()} ({LEAD_MINUTES} min from now)")
    result = provider.schedule("instagram_brand", body, when, media=media)
    print(f"provider_post_id: {result.provider_post_id}")
    print(f"scheduled_at:     {result.scheduled_at.isoformat()}")
    print()
    print("next steps:")
    print(f"  1. open Postiz UI, confirm the post shows post_type=reels with a Cloudinary video URL")
    print(f"  2. cancel before {when.isoformat()}:")
    print(f"     python scripts/smoke_test_reel_publish.py cancel {result.provider_post_id}")


def cancel(post_id: str) -> None:
    provider = PostizProvider()
    ok = provider.cancel(post_id)
    print(f"cancel {post_id}: {'ok' if ok else 'FAILED — check Postiz UI manually'}")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("schedule", "cancel"):
        sys.exit("usage: smoke_test_reel_publish.py {schedule|cancel <id>}")

    if sys.argv[1] == "schedule":
        schedule()
    else:
        if len(sys.argv) < 3:
            sys.exit("cancel requires a provider_post_id")
        cancel(sys.argv[2])


if __name__ == "__main__":
    main()
