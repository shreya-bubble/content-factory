"""Ops-level Slack notifications.

Two surfaces:
  - notify_scoring_empty: #content status when a scoring run produces no cards
  - nudge_idea_drought: #content-briefs ask for ideas when the factory is
    running out of them (at most once a day)
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import httpx

from ..settings import settings

SLACK_POST_URL = "https://slack.com/api/chat.postMessage"

_DROUGHT_NUDGE_STATE = Path("/tmp/content_factory_drought_nudge.ts")
_DROUGHT_THROTTLE_SECONDS = 24 * 60 * 60


def _post_text(channel_id: str, text: str) -> bool:
    if not settings.slack_bot_token:
        print("[notifier] SLACK_BOT_TOKEN not set — skipping")
        return False
    with httpx.Client(timeout=15) as client:
        r = client.post(
            SLACK_POST_URL,
            headers={
                "Authorization": f"Bearer {settings.slack_bot_token}",
                "Content-Type": "application/json; charset=utf-8",
            },
            json={"channel": channel_id, "text": text},
        )
        data = r.json()
    if not data.get("ok"):
        print(f"[notifier] slack post failed: {data.get('error')}")
        return False
    return True


def _content_channel_id() -> str:
    return os.environ.get("SLACK_CHANNEL_CONTENT_ID") or settings.slack_channel_content.lstrip("#")


def _briefs_channel_id() -> str:
    return os.environ.get("SLACK_CHANNEL_BRIEFS_ID") or ""


def notify_scoring_empty(
    *,
    job_name: str,
    ran: int,
    passing: int,
    threshold: float,
    top_score: float | None,
) -> None:
    """Post to #content explaining why a scoring run produced no topic cards."""
    if ran == 0:
        body = (
            f":mag: *{job_name}* ran — no atoms in the scoring pool. "
            "The briefs poller / drive watcher haven't surfaced anything recent."
        )
    else:
        top_str = f"{top_score:.1f}" if top_score is not None else "n/a"
        body = (
            f":mag: *{job_name}* ran — scored {ran} atom(s), "
            f"{passing} cleared threshold {threshold:.0f}. "
            f"Top composite was {top_str}, so no topic cards were posted."
        )
    _post_text(_content_channel_id(), body)


def _drought_throttle_ok() -> bool:
    try:
        last = float(_DROUGHT_NUDGE_STATE.read_text().strip())
    except (FileNotFoundError, ValueError):
        return True
    return (time.time() - last) >= _DROUGHT_THROTTLE_SECONDS


def _drought_throttle_stamp() -> None:
    _DROUGHT_NUDGE_STATE.write_text(str(time.time()))


def nudge_idea_drought(*, reason: str) -> bool:
    """Ask #content-briefs for fresh ideas, at most once every 24 hours."""
    if not _drought_throttle_ok():
        print("[notifier] idea nudge throttled (sent within last 24h)")
        return False
    text = (
        f"The factory is running low on ideas. {reason} "
        "Drop a post idea here when you get a second. One line is enough."
    )
    ok = _post_text(_briefs_channel_id(), text)
    if ok:
        _drought_throttle_stamp()
    return ok
