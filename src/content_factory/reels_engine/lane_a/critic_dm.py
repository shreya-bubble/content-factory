"""Slack Block Kit card for the v2 Critic.

Kept separate from qa.py's card so we can A/B the two verdicts during
the Stage-1 calibration window. Header prefix `[Critic v2]` makes them
unambiguous in the inbox.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx

from ..._shared_ssl import SHARED_SSL_CONTEXT
from ...settings import settings
from .contracts import Critique

log = logging.getLogger(__name__)

SLACK_POST_URL = "https://slack.com/api/chat.postMessage"
SLACK_OPEN_DM_URL = "https://slack.com/api/conversations.open"

_GRADE_EMOJI = {"ship": ":white_check_mark:", "tune": ":warning:", "reshoot": ":x:"}


def _bot_json_headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {settings.slack_bot_token}",
        "Content-Type": "application/json; charset=utf-8",
    }


def _open_dm(user_id: str) -> str | None:
    if not settings.slack_bot_token:
        return None
    with httpx.Client(timeout=10, verify=SHARED_SSL_CONTEXT) as client:
        r = client.post(SLACK_OPEN_DM_URL, headers=_bot_json_headers(),
                        json={"users": user_id})
        data = r.json()
    if not data.get("ok"):
        log.warning("[critic_dm] conversations.open failed: %s", data.get("error"))
        return None
    return (data.get("channel") or {}).get("id")


def _format_blocks(
    final_mp4: Path, critique: Critique, artifact_path: Path, day_number: int,
) -> tuple[list[dict[str, Any]], str]:
    emoji = _GRADE_EMOJI.get(critique.overall_grade, ":grey_question:")
    header = f"[Critic v2] {emoji} day {day_number} ({critique.overall_grade.upper()})"

    tier1_lines: list[str] = []
    for k, v in critique.deterministic_checks.items():
        mark = ":white_check_mark:" if v else ":x:"
        tier1_lines.append(f"• {mark} {k}")

    beat_lines: list[str] = []
    for beat_id, g in critique.per_beat.items():
        e = {"ship": ":white_check_mark:", "tune": ":warning:", "reshoot": ":x:"}.get(g.grade, ":grey_question:")
        fix = f" — _{g.suggested_fix}_" if g.suggested_fix else ""
        beat_lines.append(
            f"• {e} `{beat_id}` → *{g.attributed_skill}*: {g.reason}{fix}"
        )

    ref_line = "(no reference available)"
    if critique.reference_gap:
        top = ", ".join(critique.reference_gap.top_gaps[:2]) or "no gaps"
        ref_line = f"score={critique.reference_gap.score:.2f} — {top}"

    retry_lines = (
        "\n".join(
            f"• retry `{d.beat_id}` via *{d.skill}*"
            for d in critique.retry_directives
        )
        or "• (no retries suggested)"
    )

    blocks: list[dict[str, Any]] = [
        {"type": "header", "text": {"type": "plain_text", "text": header}},
        {"type": "section", "text": {"type": "mrkdwn",
            "text": "*Tier 1 (deterministic)*\n" + "\n".join(tier1_lines)}},
        {"type": "section", "text": {"type": "mrkdwn",
            "text": "*Tier 2 (per-beat Gemini Pro)*\n" + "\n".join(beat_lines or ["(no beats)"])}},
        {"type": "section", "text": {"type": "mrkdwn",
            "text": "*Tier 3 (reference gap)*\n" + ref_line}},
        {"type": "section", "text": {"type": "mrkdwn",
            "text": "*Retry directives*\n" + retry_lines}},
        {"type": "context", "elements": [
            {"type": "mrkdwn",
             "text": f"reel: `{final_mp4}`\ncritique: `{artifact_path}`"}]},
    ]
    fallback = f"[Critic v2] day {day_number}: {critique.overall_grade}"
    return blocks, fallback


def dm_critique(
    *,
    final_mp4: Path,
    critique: Critique,
    artifact_path: Path,
    day_number: int,
    user_id: str,
) -> bool:
    if not settings.slack_bot_token:
        log.warning("[critic_dm] SLACK_BOT_TOKEN not set; skipping")
        return False
    dm = _open_dm(user_id)
    if not dm:
        return False
    blocks, fallback = _format_blocks(final_mp4, critique, artifact_path, day_number)
    with httpx.Client(timeout=15, verify=SHARED_SSL_CONTEXT) as client:
        r = client.post(SLACK_POST_URL, headers=_bot_json_headers(),
                        json={"channel": dm, "text": fallback, "blocks": blocks})
        data = r.json()
    if not data.get("ok"):
        log.error("[critic_dm] chat.postMessage failed: %s", data.get("error"))
        return False
    return True
