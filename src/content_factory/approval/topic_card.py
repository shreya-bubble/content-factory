"""Slack topic card builder and poster.

For Phase 1, approval buttons are NOT wired (needs an interactivity request
URL). Instead, the user reacts with ✅ / ❌ / 🔁 emojis on the posted card,
which the Slack brief poller picks up in Phase 2.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import httpx

from ..settings import settings

SLACK_POST_URL = "https://slack.com/api/chat.postMessage"


def build_topic_card(
    *,
    atom: dict[str, Any],
    score: dict[str, Any],
    rank: int,
    total: int,
) -> dict[str, Any]:
    composite = score.get("_composite", 0)
    angle = score.get("suggested_angle", "(no angle)")
    rationale = score.get("rationale", "")
    best_channel = score.get("best_channel", "linkedin_brand")
    template = score.get("recommended_template", "-")
    title = atom.get("title") or "(untitled)"
    source_tier = atom.get("source_tier", "")
    source = atom.get("source", "")

    # Nice human channel label
    channel_labels = {
        "linkedin_brand": "LinkedIn page",
        "linkedin_personal": "LinkedIn personal",
        "x_personal": "X",
        "substack_personal": "Substack",
        "multi": "Multi-channel",
    }
    channel_label = channel_labels.get(best_channel, best_channel)

    # Score breakdown
    axes = [
        ("Brand fit", score.get("brand_fit", 0)),
        ("Audience resonance", score.get("audience_resonance", 0)),
        ("Founder POV credibility", score.get("founder_pov_credibility", 0)),
        ("Trend velocity", score.get("trend_velocity", 0)),
        ("Opinion extremity", score.get("opinion_extremity", 0)),
        ("Evidence deliverability", score.get("evidence_deliverability", 0)),
        ("Repeat risk", f"-{score.get('repeat_risk', 0)}"),
    ]
    score_lines = [f"• *{name}*: {value}" for name, value in axes]

    blocks: list[dict[str, Any]] = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": f"Topic #{rank}/{total}  ·  Composite: {composite}/100",
            },
        },
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*Angle:* {angle}\n*Channel:* {channel_label}\n*Template:* `{template}`",
            },
        },
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": f"📚 *Source:* `{source}` ({source_tier})  ·  *Title:* {title[:80]}",
                }
            ],
        },
        {"type": "divider"},
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*Why it scored:*\n{rationale}",
            },
        },
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": "*Score breakdown:*\n" + "\n".join(score_lines)},
        },
        {"type": "divider"},
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": "React with ✅ to approve & draft  ·  🔁 to regenerate  ·  ❌ to reject",
                }
            ],
        },
    ]
    return {"blocks": blocks, "text": f"Topic card #{rank}: {angle}"}


def post_card(
    channel_id: str,
    blocks: list[dict[str, Any]],
    fallback_text: str,
) -> str | None:
    """Post a Block Kit message via the bot token. Returns message ts on success."""
    if not settings.slack_bot_token:
        print("[warn] SLACK_BOT_TOKEN not set — cannot post topic card")
        return None

    with httpx.Client(timeout=15) as client:
        r = client.post(
            SLACK_POST_URL,
            headers={
                "Authorization": f"Bearer {settings.slack_bot_token}",
                "Content-Type": "application/json; charset=utf-8",
            },
            json={"channel": channel_id, "text": fallback_text, "blocks": blocks},
        )
        data = r.json()

    if not data.get("ok"):
        print(f"[error] Slack post failed: {data.get('error')}")
        return None
    return data.get("ts")


def post_digest_header(channel_id: str, total: int) -> str | None:
    """Post a single intro message before the topic cards."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    blocks = [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": "🧠 Topic digest — first run"},
        },
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"*{now}*\nScored {total} topic(s) from internal docs. "
                    "Cards follow below. React with ✅ on any you want drafted."
                ),
            },
        },
    ]
    return post_card(channel_id, blocks, f"Topic digest — {total} scored")
