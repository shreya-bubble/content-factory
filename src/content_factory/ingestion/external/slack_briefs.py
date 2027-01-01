"""Slack #content-briefs poller.

Polls the #content-briefs channel for messages (from anyone in the channel) and ingests each as a `content_briefs` row and a
`content_atoms` row with source='slack_content_briefs'.

Hashtag routing:
  #idea        — specific post idea, topic-worthy on its own, scoring bonus +30
  #direction   — strategic bias, influences scoring weights for 7 days
  #voice       — voice observation, logged for future anchor updates
  #evidence    — a link/paper to add to the evidence corpus
  #urgent      — skip 9am/5pm scoring batch, score this atom immediately

If no hashtag is present, Haiku classifies it automatically.

Author → source_tier mapping (config/team.yaml):
  someone with `expert: true`   → internal_expert  (+35 scoring bonus)
  anyone else                   → internal_product (+30 scoring bonus)

Run one-shot:
  python -m content_factory.ingestion.external.slack_briefs

Or schedule via apscheduler every 5 minutes.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any

import httpx
import yaml

from ...brain import db as brain_db
from ...brain.embed import embed_texts
from ..._shared_ssl import SHARED_SSL_CONTEXT
from ...settings import CONFIG_DIR, settings
from ..atom import ContentAtom
from ..classify import classify_atom

SLACK_HISTORY_URL = "https://slack.com/api/conversations.history"


def _bot_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {settings.slack_bot_token}"}


def _load_team() -> dict[str, Any]:
    with open(CONFIG_DIR / "team.yaml") as f:
        return yaml.safe_load(f)


def _resolve_author(slack_user_id: str, team_cfg: dict[str, Any]) -> tuple[str, str]:
    """Return (author_display_name, source_tier) for a Slack user id."""
    for member in team_cfg.get("team") or []:
        if member.get("slack_user_id") == slack_user_id:
            tier = "internal_expert" if member.get("expert") else "internal_product"
            return member.get("display_name", "team"), tier
    return f"unknown ({slack_user_id})", "internal_product"


HASHTAG_RE = re.compile(r"(?<!\w)#([a-z]+)", re.IGNORECASE)


def _extract_hashtags(text: str) -> list[str]:
    return [m.lower() for m in HASHTAG_RE.findall(text)]


def _strip_hashtags(text: str) -> str:
    return HASHTAG_RE.sub("", text).strip()


def _brief_id(channel_id: str, message_ts: str) -> str:
    """Deterministic id so re-polling is idempotent."""
    return hashlib.sha256(f"slack:{channel_id}:{message_ts}".encode()).hexdigest()[:32]


def fetch_recent_messages(channel_id: str, hours: int = 24) -> list[dict[str, Any]]:
    """Pull recent messages from the channel. Default lookback: 24h."""
    if not settings.slack_bot_token:
        return []
    oldest = (datetime.now(tz=timezone.utc).timestamp() - hours * 3600)
    params = {"channel": channel_id, "oldest": str(oldest), "limit": 200}
    with httpx.Client(timeout=20, verify=SHARED_SSL_CONTEXT) as client:
        r = client.get(SLACK_HISTORY_URL, params=params, headers=_bot_headers())
        data = r.json()
    if not data.get("ok"):
        print(f"[briefs poller] Slack error: {data.get('error')}")
        return []
    msgs = data.get("messages", [])
    # Filter out bot messages (our own cards) + thread replies
    return [
        m for m in msgs
        if not m.get("bot_id")
        and not m.get("subtype")
        and m.get("text", "").strip()
    ]


def fetch_attachment_urls(message: dict[str, Any]) -> list[str]:
    """Return any file URLs attached to the message."""
    files = message.get("files") or []
    urls: list[str] = []
    for f in files:
        url = f.get("url_private") or f.get("permalink") or ""
        if url:
            urls.append(url)
    return urls


def ingest_one_message(
    message: dict[str, Any],
    channel_id: str,
    team_cfg: dict[str, Any],
) -> str | None:
    """Ingest a single Slack message as a content_brief + content_atom.

    Returns the created atom_id on success, None if skipped.
    """
    message_ts = message.get("ts", "")
    if not message_ts:
        return None

    brief_id = _brief_id(channel_id, message_ts)

    # Skip if we've already ingested this message
    with brain_db.connect() as conn:
        if brain_db.brief_id_exists(conn, brief_id):
            return None

    user_id = message.get("user", "")
    text = message.get("text", "")
    hashtags = _extract_hashtags(text)
    clean_text = _strip_hashtags(text)
    author_name, source_tier = _resolve_author(user_id, team_cfg)
    attachments = fetch_attachment_urls(message)

    print(f"[briefs poller] ingesting: {author_name} · tags={hashtags} · {clean_text[:80]}")

    # 1. Insert the raw brief row
    received_ts = float(message_ts)
    brief_row = {
        "id": brief_id,
        "source": "slack_content_briefs",
        "author_name": author_name,
        "author_slack_id": user_id,
        "hashtags": hashtags,
        "body": clean_text,
        "attachment_urls": attachments,
        "received_at": received_ts,
        "processing_status": "pending",
    }
    with brain_db.connect() as conn:
        brain_db.upsert_content_brief(conn, brief_row)

    # 2. Classify the content via Haiku (unless it's too short)
    if len(clean_text) < 20:
        with brain_db.connect() as conn:
            brain_db.mark_brief_processed(
                conn, brief_id, atom_id=None, status="processed",
                error="too_short_to_ingest",
            )
        return None

    try:
        tags = classify_atom(f"Brief from {author_name}", clean_text)
    except Exception as exc:
        tags = {
            "topics": [],
            "focus_drivers": [],
            "audience_fit": {},
            "sentiment_to_brand": "friendly",
        }
        print(f"  [warn] classification failed: {exc}")

    # 3. Build the ContentAtom
    atom_id = ContentAtom.make_id(
        source="slack_content_briefs",
        url=f"slack://{channel_id}/{message_ts}",
        published_at=datetime.fromtimestamp(received_ts, tz=timezone.utc),
        body=clean_text,
    )
    atom = ContentAtom(
        id=atom_id,
        source="slack_content_briefs",
        source_tier=source_tier,
        title=f"{author_name} · {(hashtags[0] if hashtags else 'brief')}",
        body=clean_text,
        url=f"slack://{channel_id}/{message_ts}",
        author=author_name,
        published_at=datetime.fromtimestamp(received_ts, tz=timezone.utc),
        topics=tags.get("topics", []),
        focus_drivers=tags.get("focus_drivers", []),
        audience_fit=tags.get("audience_fit", {}),
        sentiment_to_brand=tags.get("sentiment_to_brand", "friendly"),
        raw={
            "slack_ts": message_ts,
            "slack_user_id": user_id,
            "slack_channel": channel_id,
            "hashtags": hashtags,
            "attachment_urls": attachments,
        },
    )

    # 4. Embed and upsert
    vectors = embed_texts([f"{atom.title}\n\n{atom.body}"])
    atom.embedding = vectors[0]
    with brain_db.connect() as conn:
        brain_db.upsert_atom(conn, atom)
        brain_db.mark_brief_processed(
            conn, brief_id, atom_id=atom.id, status="processed"
        )

    print(f"  ✓ atom {atom.id} created")
    return atom.id


def run_once(lookback_hours: int = 24) -> int:
    """One polling pass. Returns number of new atoms created."""
    import os
    channel_id = os.environ.get("SLACK_CHANNEL_BRIEFS_ID") or ""

    team_cfg = _load_team()
    messages = fetch_recent_messages(channel_id, hours=lookback_hours)
    if not messages:
        print(f"[briefs poller] no new messages in last {lookback_hours}h")
        return 0

    print(f"[briefs poller] found {len(messages)} message(s), processing...")
    created = 0
    urgent_atom_ids: list[str] = []
    for msg in messages:
        try:
            atom_id = ingest_one_message(msg, channel_id, team_cfg)
            if atom_id:
                created += 1
                tags = _extract_hashtags(msg.get("text", ""))
                if "urgent" in tags:
                    urgent_atom_ids.append(atom_id)
        except Exception as exc:
            print(f"  [error] {exc}")

    print(f"[briefs poller] created {created} new atom(s)")

    if urgent_atom_ids:
        print(f"[briefs poller] {len(urgent_atom_ids)} marked #urgent — would trigger immediate scoring (Phase 2)")
        # TODO Phase 2: run scoring immediately for these atoms

    return created


def main() -> None:
    run_once()


if __name__ == "__main__":
    main()
