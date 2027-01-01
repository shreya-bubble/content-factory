"""Post-publish announcer — fires a #content broadcast once an IG post goes live.

Walks every `state=scheduled` packet whose `scheduled_at_iso` has passed,
asks Postiz for the post's `releaseURL` (set after Postiz successfully
publishes to Meta), and once we have a public URL:

  1. Posts a TOP-LEVEL Block Kit card in #content (not a thread reply) with
     the URL, the post hook, repost angles + comment prompts (LLM-generated),
     and `cc @boost_squad` mentions. Mirrors the existing `announce` CLI.
  2. Posts a thread reply on the original packet card pointing back to the
     announcement so the in-thread audit trail stays intact.
  3. Messages the owner with the URL.

Then transitions the packet to `published` and sets `published_announced=True`
so it never fires twice.

Cron-friendly: idempotent, single-shot, swallows per-packet errors.

Designed as a separate poller (not folded into packet_signoff_poller) because
the work is fundamentally different: signoff_poller checks a Slack reaction;
this poller polls an external HTTP API and writes user-visible nudges. Mixing
them risks one slow check blocking the other.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import yaml

from .._shared_ssl import SHARED_SSL_CONTEXT
from ..settings import settings
from . import packet_state
from .packet_state import PacketState

log = logging.getLogger(__name__)

SLACK_POST_URL = "https://slack.com/api/chat.postMessage"
SLACK_OPEN_DM_URL = "https://slack.com/api/conversations.open"

# Resolved from team.yaml at module load — kept simple. If the roster shifts
# we'll re-resolve on next deploy.
OWNER_UID = settings.critic_v2_dm_user_id  # set CRITIC_V2_DM_USER_ID in .env

TEAM_YAML = Path(__file__).resolve().parent.parent.parent.parent / "config" / "team.yaml"

# Channel-aware label for the announcement header.
_CHANNEL_LABELS = {
    "instagram_brand": ("Instagram", "brand account"),
    "linkedin_brand": ("LinkedIn", "company page"),
    "linkedin_personal": ("LinkedIn", "personal account"),
    "x_personal": ("X", "personal account"),
    "substack_brand": ("Substack", "newsletter"),
}


def _content_channel_id() -> str:
    return os.environ.get("SLACK_CHANNEL_CONTENT_ID") or ""


def _bot_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {settings.slack_bot_token}"}


def _bot_json_headers() -> dict[str, str]:
    return {**_bot_headers(), "Content-Type": "application/json; charset=utf-8"}


# ---- Postiz lookup ----------------------------------------------------------


def fetch_postiz_release_url(provider_post_id: str, scheduled_at: datetime | None = None) -> str | None:
    """Ask Postiz for the public-platform URL of a scheduled post.

    Postiz v2.21.7 has no `GET /public/v1/posts/{id}` endpoint (verified
    2026-05-01). Use the list endpoint `GET /public/v1/posts` which requires
    `startDate` + `endDate` and returns the full Post records including
    `releaseURL`. We pull a 48h window centered on `scheduled_at` (default:
    last 24h) and find our post by id.

    Returns the IG/LI/X public URL once Meta has accepted the publish; None
    while still scheduled or if the post errored.
    """
    if not provider_post_id:
        return None
    base = settings.postiz_base_url.rstrip("/")
    headers = {"Authorization": settings.postiz_api_key}
    anchor = scheduled_at or datetime.now()
    if anchor.tzinfo is None:
        anchor = anchor.replace(tzinfo=UTC)
    start = (anchor - timedelta(hours=24)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    end = (anchor + timedelta(hours=24)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        with httpx.Client(timeout=15) as client:
            r = client.get(
                f"{base}/public/v1/posts",
                headers=headers,
                params={"startDate": start, "endDate": end},
            )
            if r.status_code != 200:
                return None
            data = r.json()
    except Exception:
        return None

    posts = data.get("posts", []) if isinstance(data, dict) else []
    for p in posts:
        if not isinstance(p, dict):
            continue
        if p.get("id") != provider_post_id:
            continue
        # Only treat PUBLISHED state as live. ERROR posts may still have a
        # releaseURL (the publish succeeded but a follow-up call like firstComment
        # failed); we don't want to announce an errored post.
        if p.get("state") != "PUBLISHED":
            return None
        url = p.get("releaseURL")
        if isinstance(url, str) and url.startswith("http"):
            return url
    return None


# ---- Slack hooks ------------------------------------------------------------


def post_in_content_thread(channel_id: str, parent_ts: str, text: str) -> None:
    if not parent_ts:
        return
    with httpx.Client(timeout=15, verify=SHARED_SSL_CONTEXT) as client:
        client.post(
            SLACK_POST_URL,
            headers=_bot_json_headers(),
            json={"channel": channel_id, "thread_ts": parent_ts, "text": text},
        )


def open_dm_channel(user_id: str) -> str | None:
    """Resolve a Slack user-id to a DM channel id (im.channel)."""
    with httpx.Client(timeout=10, verify=SHARED_SSL_CONTEXT) as client:
        r = client.post(
            SLACK_OPEN_DM_URL,
            headers=_bot_json_headers(),
            json={"users": user_id},
        )
        data = r.json()
    if not data.get("ok"):
        return None
    return (data.get("channel") or {}).get("id")


def dm_user(user_id: str, text: str) -> None:
    dm_channel = open_dm_channel(user_id)
    if not dm_channel:
        return
    with httpx.Client(timeout=15, verify=SHARED_SSL_CONTEXT) as client:
        client.post(
            SLACK_POST_URL,
            headers=_bot_json_headers(),
            json={"channel": dm_channel, "text": text},
        )


# ---- boost-squad mentions ---------------------------------------------------


def load_boost_squad_mentions() -> str:
    """Return space-separated `<@Uxxxx>` mentions for everyone in
    `team.yaml#boost_squad`. Falls back to empty string on any failure
    rather than blocking the announcement."""
    if not TEAM_YAML.exists():
        log.warning("team.yaml not found at %s — skipping boost_squad", TEAM_YAML)
        return ""
    try:
        data = yaml.safe_load(TEAM_YAML.read_text()) or {}
    except Exception as exc:
        log.warning("team.yaml parse failed: %s", exc)
        return ""
    squad_keys: list[str] = data.get("boost_squad") or []
    if not squad_keys:
        return ""
    index: dict[str, str] = {}
    for person in data.get("team") or []:
        if person.get("key") and person.get("slack_user_id"):
            index[person["key"]] = person["slack_user_id"]
    return " ".join(f"<@{index[k]}>" for k in squad_keys if index.get(k))


# ---- LLM angles -------------------------------------------------------------


_ANGLE_PROMPT = """You are helping a team boost a freshly-published \
post by suggesting how teammates can repost it with their own framing. \
The goal is variety — each angle should read like a different human wrote \
it, not a template.

Here is the post body:
---
{body}
---

Produce JSON with this exact shape:
{{
  "repost_angles": [
    {{"framing": "<one short sentence a teammate could write above the reshare — first person, specific, not generic>", "why": "<1 line: who this angle resonates with>"}},
    ... (exactly 3 entries, each clearly different in tone/angle)
  ],
  "comment_prompts": [
    "<a question or observation a teammate could drop as a comment that would invite real replies — not 'great post'>",
    ... (exactly 2 entries)
  ]
}}

Rules:
- No hashtags. No emoji. No "check this out" / "must read" phrasing.
- Each angle <= 25 words.
- At least one comment prompt should be a genuine question the post leaves unanswered.
- Return ONLY the JSON, no prose before or after."""


def generate_angles(body: str) -> dict[str, Any]:
    """Best-effort: returns {repost_angles: [...], comment_prompts: [...]}.
    On any LLM failure, returns empty lists so the announcement still posts."""
    try:
        from ..llm import call_messages

        text = call_messages(
            messages=[{"role": "user", "content": _ANGLE_PROMPT.format(body=body[:4000])}],
            max_tokens=800,
        )
        if text.startswith("```"):
            text = text.strip("`")
            if "\n" in text:
                text = text.split("\n", 1)[1]
            if text.endswith("```"):
                text = text[:-3]
        return json.loads(text)
    except Exception as exc:
        log.warning("angle generation failed: %s — posting without angles", exc)
        return {"repost_angles": [], "comment_prompts": []}


# ---- Block Kit card ---------------------------------------------------------


def build_card(
    state: PacketState, url: str, angles: dict[str, Any], squad_mentions: str
) -> tuple[list[dict[str, Any]], str]:
    platform_label, handle_label = _CHANNEL_LABELS.get(
        state.channel, (state.channel, "")
    )
    hook = state.body.strip().splitlines()[0][:240] if state.body.strip() else ""

    angle_lines = []
    for i, a in enumerate(angles.get("repost_angles", []) or [], 1):
        angle_lines.append(f"*{i}.* {a.get('framing', '')}\n   _{a.get('why', '')}_")
    comment_lines = []
    for c in (angles.get("comment_prompts", []) or []):
        comment_lines.append(f"• {c}")

    header_text = f":tada: New {platform_label} post is live"
    if handle_label:
        header_text += f" — {handle_label}"

    blocks: list[dict[str, Any]] = [
        {"type": "header", "text": {"type": "plain_text", "text": header_text}},
        {"type": "section", "text": {"type": "mrkdwn", "text": f"> {hook}"}},
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"<{url}|Open the post on {platform_label} →>",
            },
        },
    ]
    if angle_lines:
        blocks.extend([
            {"type": "divider"},
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": (
                        "*If you'd like to reshare, here are three angles* — "
                        "pick one that fits your voice, rewrite freely:\n\n"
                        + "\n\n".join(angle_lines)
                    ),
                },
            },
        ])
    if comment_lines:
        blocks.extend([
            {"type": "divider"},
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": "*Or drop a comment.* Starter prompts:\n" + "\n".join(comment_lines),
                },
            },
        ])
    blocks.append({
        "type": "context",
        "elements": [{
            "type": "mrkdwn",
            "text": (
                "First-hour engagement carries the algorithm. Reshares + comments help "
                "only when they're genuine — skip if it's not in your wheelhouse."
            ),
        }],
    })
    if squad_mentions:
        blocks.append({
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"cc {squad_mentions}"},
        })
    return blocks, f"New {platform_label} post live: {url}"


def post_announcement(channel_id: str, blocks: list[dict[str, Any]], fallback: str) -> str | None:
    """Top-level chat.postMessage. Returns parent ts on success."""
    with httpx.Client(timeout=20, verify=SHARED_SSL_CONTEXT) as client:
        r = client.post(
            SLACK_POST_URL,
            headers=_bot_json_headers(),
            json={
                "channel": channel_id,
                "text": fallback,
                "blocks": blocks,
                "unfurl_links": False,
                "unfurl_media": False,
            },
        )
        data = r.json()
    if not data.get("ok"):
        log.warning("announcement post failed: %s", data.get("error"))
        return None
    return data.get("ts")


# ---- per-packet processing --------------------------------------------------


def announce(state: PacketState, channel_id: str) -> bool:
    """Post the published URL to #content. Nothing else.

    2026-05-15: #content is link-only. The announcer used to fire a Block Kit
    card with repost angles + boost-squad cc + a thread back-reference + a DM
    to the owner. All of that is gone — the channel only sees the public URL
    once Postiz confirms the post is live.
    """
    scheduled_at: datetime | None = None
    if state.scheduled_at_iso:
        try:
            scheduled_at = datetime.fromisoformat(state.scheduled_at_iso)
        except ValueError:
            scheduled_at = None
    url = state.published_url or fetch_postiz_release_url(
        state.provider_post_id or "", scheduled_at=scheduled_at
    )
    if not url:
        return False

    state.published_url = url

    with httpx.Client(timeout=15, verify=SHARED_SSL_CONTEXT) as client:
        client.post(
            SLACK_POST_URL,
            headers=_bot_json_headers(),
            json={
                "channel": channel_id,
                "text": url,
                "unfurl_links": True,
                "unfurl_media": True,
            },
        )

    state.status = "published"
    state.published_announced = True
    state.save()
    print(f"[announcer] {state.date}#{state.block_index:02d} announced "
          f"(url={url})")
    return True


def process_packet(state: PacketState, channel_id: str) -> None:
    if state.status != "scheduled":
        return
    if state.published_announced:
        return
    if not state.scheduled_at_iso:
        return
    try:
        scheduled_at = datetime.fromisoformat(state.scheduled_at_iso)
    except ValueError:
        return
    # Don't poll Postiz before the publish time has passed; we waste API calls
    # and Postiz won't have the URL yet anyway.
    if datetime.now(scheduled_at.tzinfo) < scheduled_at:
        return

    announce(state, channel_id)


# ---- entry point ------------------------------------------------------------


def run_once() -> int:
    """Walk all `scheduled` packets and announce any that are now live.
    Returns count of newly announced packets."""
    scheduled = packet_state.list_with_status("scheduled")
    if not scheduled:
        return 0

    channel_id = _content_channel_id()
    announced = 0
    for state in scheduled:
        try:
            before = state.status
            process_packet(state, channel_id)
            if state.status != before:
                announced += 1
        except Exception as exc:
            print(f"[announcer] error on {state.date}#{state.block_index:02d}: {exc}")
            continue
    return announced


def main() -> None:
    n = run_once()
    print(f"[announcer] {n} packet(s) announced this cycle")


if __name__ == "__main__":
    main()
