"""Poll Slack #content for sign-off reactions on packet cards.

Walks every `state/packets/*/<idx>.json` in `drafted` status, decides whether
to clear the gate, and (if so) schedules the post to Postiz.

Every post waits for one ✅ on its Slack card. Anyone in the channel can give it.

Designed to be cron-friendly: idempotent, single-shot, swallow per-packet
errors so a single bad row doesn't block the rest.

This poller is intentionally separate from `approval/reaction_poller`
which runs against the drafts in the database. Packets
have a different state model and a different reviewer-resolution path; sharing
one poller would muddle both. They share the Slack thread-fetch primitives
to keep the API surface consistent.
"""

from __future__ import annotations

from typing import Any

import httpx

from .._shared_ssl import SHARED_SSL_CONTEXT
from ..settings import settings
from . import packet_state
from .base import MediaAsset
from .packet_state import PacketState
from .router import PublishingRouter

SLACK_REPLIES_URL = "https://slack.com/api/conversations.replies"
SLACK_POST_URL = "https://slack.com/api/chat.postMessage"

CHECKMARK_REACTION_NAMES = {
    "white_check_mark", "heavy_check_mark", "ballot_box_with_check",
}


def _bot_headers() -> dict[str, str]:
    # Authorization only. Pinning a JSON
    # content-type breaks form-encoded Slack endpoints (no_item_specified).
    return {"Authorization": f"Bearer {settings.slack_bot_token}"}


def _content_channel_id() -> str:
    import os
    return os.environ.get("SLACK_CHANNEL_CONTENT_ID") or ""


def fetch_thread_messages(channel_id: str, parent_ts: str) -> list[dict[str, Any]]:
    with httpx.Client(timeout=20, verify=SHARED_SSL_CONTEXT) as client:
        r = client.post(
            SLACK_REPLIES_URL,
            headers=_bot_headers(),
            data={"channel": channel_id, "ts": parent_ts, "limit": "200"},
        )
        data = r.json()
    if not data.get("ok"):
        return []
    return data.get("messages", [])


def reviewers_who_approved(parent_message: dict[str, Any]) -> set[str]:
    """Return Slack user IDs who ✅-reacted on the parent message."""
    approved: set[str] = set()
    for reaction in parent_message.get("reactions", []) or []:
        if reaction.get("name") not in CHECKMARK_REACTION_NAMES:
            continue
        for uid in reaction.get("users", []) or []:
            approved.add(uid)
    return approved


def process_packet(state: PacketState, channel_id: str, router: PublishingRouter) -> None:
    """Move one packet through the next legal state transition, if any.

    A post is scheduled once anyone has ✅-reacted on its Slack card.
    """
    if state.status != "drafted":
        return  # already past sign-off; nothing for this poller to do

    # 2026-05-03: temporary IG halt while iterating on Reel quality
    # (subtitles + pronunciation + script). Block at the signoff stage so
    # drafts still surface to #content for review but don't push to Postiz.
    # Flip `INSTAGRAM_PUBLISH_PAUSED=false` in .env to resume.
    if (
        settings.instagram_publish_paused
        and (state.channel or "").startswith("instagram_")
    ):
        print(
            f"[packet poller] {state.date}#{state.block_index:02d} channel="
            f"{state.channel} paused (INSTAGRAM_PUBLISH_PAUSED=true); "
            f"skipping push to Postiz"
        )
        return

    # Anything missing here (the card, Slack's reply) means "not approved":
    # a post never goes out because of an error.
    if not state.slack_ts:
        return
    messages = fetch_thread_messages(channel_id, state.slack_ts)
    if not messages or messages[0].get("ts") != state.slack_ts:
        return
    card = messages[0]
    approvers = reviewers_who_approved(card) - {card.get("user")}  # not the bot itself
    if not approvers:
        return  # still waiting for someone's ✅

    state.status = "signed_off"
    state.save()
    print(f"[packet poller] {state.date}#{state.block_index:02d} cleared "
          f"(approved by {min(approvers)}); scheduling now")
    _push_to_postiz(state, channel_id, router)


def _find_existing_postiz_post(channel: str, scheduled_at) -> str | None:
    """Query Postiz for any post on this channel at this exact scheduled time.

    Returns the provider post id if one exists (QUEUE or PUBLISHED), else None.
    Used as an idempotency guard before _push_to_postiz creates a new post.

    Matches on (publishDate == scheduled_at ISO, integration.id == channel_id).
    Postiz's /public/v1/posts endpoint returns posts in the requested date
    window; we look for an exact publishDate match since the factory always
    schedules at top-of-hour slot times.
    """
    from datetime import datetime, timedelta, timezone

    channel_to_postiz = {
        "linkedin_brand": settings.postiz_channel_linkedin_brand,
        "linkedin_personal": settings.postiz_channel_linkedin_personal,
        "x_personal": settings.postiz_channel_x_personal,
        "instagram_brand": settings.postiz_channel_instagram_brand,
    }
    integration_id = channel_to_postiz.get(channel)
    if not integration_id:
        return None

    # Normalise scheduled_at to UTC so we compare apples to apples.
    if scheduled_at.tzinfo is None:
        return None
    scheduled_utc = scheduled_at.astimezone(timezone.utc)
    target_iso = scheduled_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z")

    # Narrow window around the target so we don't pull the entire year.
    window_start = (scheduled_utc - timedelta(minutes=1)).isoformat()
    window_end = (scheduled_utc + timedelta(minutes=1)).isoformat()

    try:
        r = httpx.get(
            f"{settings.postiz_base_url}/public/v1/posts",
            headers={"Authorization": settings.postiz_api_key},
            params={"startDate": window_start, "endDate": window_end},
            timeout=10,
            verify=SHARED_SSL_CONTEXT,
        )
        r.raise_for_status()
        posts = r.json().get("posts", [])
    except Exception as exc:
        # Fail open: if we can't query Postiz, don't block the push.
        # A duplicate is better than missing a scheduled slot.
        print(f"[idempotency guard] Postiz query failed: {exc}; proceeding")
        return None

    for p in posts:
        publish_date = p.get("publishDate") or ""
        integration = (p.get("integration") or {}).get("id") or ""
        state_ = p.get("state") or ""
        if (
            publish_date == target_iso
            and integration == integration_id
            and state_ in ("QUEUE", "PUBLISHED")
        ):
            return p.get("id")
    return None


def _push_to_postiz(state: PacketState, channel_id: str, router: PublishingRouter) -> None:
    """Call router.schedule with the packet's media + body. On success move to
    `scheduled`; on failure keep `signed_off` and record the error.

    Idempotency guard: before scheduling, query Postiz for any existing
    QUEUE/PUBLISHED post at the same (publishDate, integration) pair. If
    one exists, skip the push and adopt the existing provider_post_id so
    we don't create duplicates even under operator error (manual resets,
    state-file mistakes, failed Postiz deletes).
    """
    from datetime import datetime

    try:
        scheduled_at = datetime.fromisoformat(state.scheduled_at_iso)

        existing_id = _find_existing_postiz_post(state.channel or "", scheduled_at)
        if existing_id:
            state.provider_post_id = existing_id
            state.status = "scheduled"
            state.last_error = None
            state.save()
            print(
                f"[packet poller] {state.date}#{state.block_index:02d} already "
                f"scheduled in Postiz at {scheduled_at.isoformat()}; adopted "
                f"existing id={existing_id} (idempotency guard)"
            )
            return

        media = [MediaAsset(path=p, kind="image") for p in state.media_paths]
        result = router.schedule(
            state.channel,  # type: ignore[arg-type]
            state.body,
            scheduled_at,
            media=media,
            first_comment=state.first_comment,
        )
        state.provider_post_id = result.provider_post_id
        state.published_url = result.url
        state.status = "scheduled"
        state.last_error = None
        state.save()
        print(f"[packet poller] {state.date}#{state.block_index:02d} scheduled "
              f"in Postiz (id={result.provider_post_id})")
    except Exception as exc:
        state.status = "error"
        state.last_error = f"{type(exc).__name__}: {exc}"
        state.save()
        print(f"[packet poller] {state.date}#{state.block_index:02d} push failed: {exc}")


def _post_thread_reply(channel_id: str, parent_ts: str, text: str) -> None:
    if not parent_ts:
        return
    headers = {
        "Authorization": f"Bearer {settings.slack_bot_token}",
        "Content-Type": "application/json; charset=utf-8",
    }
    with httpx.Client(timeout=15, verify=SHARED_SSL_CONTEXT) as client:
        client.post(
            SLACK_POST_URL,
            headers=headers,
            json={"channel": channel_id, "thread_ts": parent_ts, "text": text},
        )


# ---- entry point ------------------------------------------------------------


def run_once() -> int:
    """Process every drafted packet. Returns count moved off `drafted`."""
    drafted = packet_state.list_with_status("drafted")
    if not drafted:
        return 0

    channel_id = _content_channel_id()
    router = PublishingRouter()
    moved = 0
    for state in drafted:
        try:
            before = state.status
            process_packet(state, channel_id, router)
            if state.status != before:
                moved += 1
        except Exception as exc:
            print(f"[packet poller] error on {state.date}#{state.block_index:02d}: {exc}")
            continue
    return moved


def main() -> None:
    n = run_once()
    print(f"[packet poller] {n} packet(s) advanced this cycle")


if __name__ == "__main__":
    main()
