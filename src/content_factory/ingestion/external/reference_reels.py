"""Slack #content-references poller.

Polls a curated Slack channel for new posts containing video attachments.
For each new post, replies in-thread with a "queued — react ✅ to ingest" card.
On the next poll cycle, reads reactions on the bot's card and either runs
the ingestion pipeline (download → S3 → transcribe → Gemini analyse →
ContentAtom) or marks the card skipped.

Pattern mirrors `slack_briefs.py` for poll/dedup and `approval/reaction_poller.py`
for Slack auth/header conventions (Authorization-only — pinning Content-Type
broke reactions.get historically).

Run one-shot:
    uv run python -m content_factory.ingestion.external.reference_reels
"""

from __future__ import annotations

import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import boto3
import httpx

from ..._shared_ssl import SHARED_SSL_CONTEXT
from ...brain import db as brain_db
from ...brain.embed import embed_texts
from ...settings import settings
from ..media.transcribe import transcribe_mp4
from ..media.video_analyze import analyze, compose_atom_from_analysis
from . import url_fetch

SLACK_HISTORY_URL = "https://slack.com/api/conversations.history"
SLACK_REPLIES_URL = "https://slack.com/api/conversations.replies"
SLACK_POST_URL = "https://slack.com/api/chat.postMessage"
SLACK_REACTIONS_GET = "https://slack.com/api/reactions.get"
SLACK_UPDATE_URL = "https://slack.com/api/chat.update"
SLACK_USERS_INFO = "https://slack.com/api/users.info"
SLACK_AUTH_TEST = "https://slack.com/api/auth.test"

QUEUED_PREFIX = "🎬 reference-reel queued"
INGESTED_PREFIX = "✅ reference-reel ingested"
SKIPPED_PREFIX = "❌ reference-reel skipped"
ERRORED_PREFIX = "⚠️ reference-reel errored"

# Slack normalises emoji to :name: form on read but accepts unicode on post,
# so prefix match on a stable substring instead of the rendered card heading.
_STATE_TOKENS: tuple[tuple[str, str], ...] = (
    ("reference-reel queued", "queued"),
    ("reference-reel ingested", "ingested"),
    ("reference-reel skipped", "skipped"),
    ("reference-reel errored", "errored"),
)

APPROVE_EMOJIS = {"white_check_mark", "heavy_check_mark", "thumbsup", "+1"}
REJECT_EMOJIS = {"x", "no_entry", "no_entry_sign", "thumbsdown", "-1"}
RETRY_EMOJIS = {"arrows_counterclockwise", "repeat"}


def _bot_headers() -> dict[str, str]:
    # Authorization-only — see approval/reaction_poller.py for the post-mortem
    # on why pinning Content-Type breaks reactions.get / conversations.replies.
    return {"Authorization": f"Bearer {settings.slack_bot_token}"}


def _boto_kwargs() -> dict[str, str]:
    if settings.aws_access_key_id and settings.aws_secret_access_key:
        return {
            "aws_access_key_id": settings.aws_access_key_id,
            "aws_secret_access_key": settings.aws_secret_access_key,
        }
    return {}


# --- Slack reads ----------------------------------------------------------

def fetch_recent_messages(channel_id: str, hours: int = 48) -> list[dict[str, Any]]:
    if not settings.slack_bot_token or not channel_id:
        return []
    oldest = datetime.now(tz=timezone.utc).timestamp() - hours * 3600
    with httpx.Client(timeout=20, verify=SHARED_SSL_CONTEXT) as client:
        r = client.get(
            SLACK_HISTORY_URL,
            params={"channel": channel_id, "oldest": str(oldest), "limit": 200},
            headers=_bot_headers(),
        )
        data = r.json()
    if not data.get("ok"):
        print(f"[reference reels] Slack history error: {data.get('error')}")
        return []
    msgs = data.get("messages", [])
    return [m for m in msgs if not m.get("bot_id") and not m.get("subtype")]


def first_video_file(message: dict[str, Any]) -> dict[str, Any] | None:
    for f in message.get("files") or []:
        mime = (f.get("mimetype") or "").lower()
        if mime.startswith("video/"):
            return f
    return None


def fetch_thread_replies(channel_id: str, parent_ts: str) -> list[dict[str, Any]]:
    with httpx.Client(timeout=15, verify=SHARED_SSL_CONTEXT) as client:
        r = client.post(
            SLACK_REPLIES_URL,
            headers=_bot_headers(),
            data={"channel": channel_id, "ts": parent_ts, "limit": 50},
        )
        data = r.json()
    if not data.get("ok"):
        return []
    return data.get("messages", []) or []


def fetch_reactions(channel_id: str, ts: str) -> set[str]:
    with httpx.Client(timeout=15, verify=SHARED_SSL_CONTEXT) as client:
        r = client.post(
            SLACK_REACTIONS_GET,
            headers=_bot_headers(),
            data={"channel": channel_id, "timestamp": ts, "full": "true"},
        )
        data = r.json()
    if not data.get("ok"):
        return set()
    return {x["name"] for x in (data.get("message", {}).get("reactions") or [])}


def fetch_bot_user_id() -> str | None:
    with httpx.Client(timeout=10, verify=SHARED_SSL_CONTEXT) as client:
        r = client.post(SLACK_AUTH_TEST, headers=_bot_headers())
        data = r.json()
    return data.get("user_id") if data.get("ok") else None


def lookup_user_display_name(user_id: str) -> str:
    with httpx.Client(timeout=10, verify=SHARED_SSL_CONTEXT) as client:
        r = client.post(
            SLACK_USERS_INFO, headers=_bot_headers(), data={"user": user_id},
        )
        data = r.json()
    if not data.get("ok"):
        return user_id
    profile = (data.get("user") or {}).get("profile") or {}
    return profile.get("real_name") or profile.get("display_name") or user_id


# --- Slack writes ---------------------------------------------------------

def post_queued_card(channel_id: str, parent_ts: str, file_size_bytes: int | None = None) -> str | None:
    size_clause = f"Size: {file_size_bytes // 1024} KB. " if file_size_bytes else ""
    text = (
        f"{QUEUED_PREFIX}\n"
        f"React ✅ to ingest, ❌ to skip. {size_clause}"
        f"(Reactions are read on the next poll cycle — usually within 5 minutes.)"
    )
    with httpx.Client(timeout=15, verify=SHARED_SSL_CONTEXT) as client:
        r = client.post(
            SLACK_POST_URL,
            headers=_bot_headers(),
            data={"channel": channel_id, "thread_ts": parent_ts, "text": text},
        )
        data = r.json()
    if not data.get("ok"):
        print(f"[reference reels] post error: {data.get('error')}")
        return None
    return data.get("ts")


def update_card(channel_id: str, ts: str, text: str) -> None:
    with httpx.Client(timeout=15, verify=SHARED_SSL_CONTEXT) as client:
        r = client.post(
            SLACK_UPDATE_URL,
            headers=_bot_headers(),
            data={"channel": channel_id, "ts": ts, "text": text},
        )
        data = r.json()
    if not data.get("ok"):
        print(f"[reference reels] update_card failed: {data.get('error')}")


# --- Card state machine ---------------------------------------------------

def _resolve_card(channel_id: str, parent_ts: str, bot_user_id: str) -> dict[str, Any] | None:
    """Find the bot's most relevant card in a thread.

    Prefers the latest non-terminal card (queued/errored) so that re-posted
    cards from a 🔁 retry path supersede stale ones, and so terminal cards
    (ingested/skipped) don't block a fresh queued card from being processed.
    Falls back to the latest terminal card so we don't spam new cards when
    everything is already done.
    """
    candidates: list[dict[str, Any]] = []
    for reply in fetch_thread_replies(channel_id, parent_ts):
        if reply.get("user") != bot_user_id:
            continue
        text = reply.get("text", "")
        for token, state in _STATE_TOKENS:
            if token in text:
                candidates.append({"ts": reply["ts"], "text": text, "state": state})
                break
    if not candidates:
        return None
    non_terminal = [c for c in candidates if c["state"] in ("queued", "errored")]
    return non_terminal[-1] if non_terminal else candidates[-1]


# --- Pipeline -------------------------------------------------------------

def probe_duration_seconds(mp4_path: Path) -> float:
    """Use ffprobe to get the duration of an MP4 in seconds."""
    import subprocess
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(mp4_path),
        ],
        check=True, capture_output=True, text=True,
    )
    return float(result.stdout.strip())


def download_slack_file(file_url_private: str, dest_path: Path) -> None:
    """Slack file URLs require the bot token in Authorization."""
    with httpx.Client(timeout=120, verify=SHARED_SSL_CONTEXT) as client:
        r = client.get(file_url_private, headers=_bot_headers())
        r.raise_for_status()
        dest_path.write_bytes(r.content)


def upload_to_s3(local_path: Path) -> str:
    s3 = boto3.client("s3", region_name="ap-south-1", **_boto_kwargs())
    bucket = settings.reels_s3_bucket
    key = f"{settings.reference_reels_s3_prefix}{uuid.uuid4().hex}{local_path.suffix}"
    s3.upload_file(str(local_path), bucket, key)
    return f"s3://{bucket}/{key}"


def process_one(message: dict[str, Any], channel_id: str, bot_user_id: str) -> str | None:
    """Drive a single parent-message → atom pipeline if reactions warrant it.

    Returns atom_id on successful ingest, None if no action taken or skipped.
    """
    parent_ts = message.get("ts")
    f = first_video_file(message)
    url = url_fetch.find_supported_url(message.get("text") or "") if not f else None
    if not parent_ts or (not f and not url):
        return None

    card = _resolve_card(channel_id, parent_ts, bot_user_id)
    if not card:
        return None

    reactions = fetch_reactions(channel_id, card["ts"])
    state = card["state"]

    if state == "queued" and reactions & APPROVE_EMOJIS:
        action = "ingest"
    elif state == "queued" and reactions & REJECT_EMOJIS:
        update_card(channel_id, card["ts"], f"{SKIPPED_PREFIX}\nNo atom written.")
        return None
    elif state == "errored" and (reactions & RETRY_EMOJIS or reactions & APPROVE_EMOJIS):
        action = "ingest"
    else:
        return None

    # Short-circuit: if we've already ingested this exact public URL,
    # skip the expensive fetch+transcribe+Gemini pipeline. Two teammates
    # posting the same reel produce one atom (real idempotency).
    if url:
        with brain_db.connect() as conn:
            existing_atom_id = brain_db.find_atom_by_url(
                conn, "slack_reference_reel", url
            )
        if existing_atom_id:
            update_card(
                channel_id, card["ts"],
                f"{INGESTED_PREFIX}\nAtom `{existing_atom_id}` (already in corpus from a prior post).",
            )
            return existing_atom_id

    submitter_id = message.get("user", "")
    submitter_name = lookup_user_display_name(submitter_id)
    submitter_note = (message.get("text") or "").strip()

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            origin_url: str | None = None
            origin_platform: str | None = None

            if f:
                local_mp4 = tmp_path / f"{uuid.uuid4().hex}.mp4"
                download_slack_file(f.get("url_private") or "", local_mp4)
                origin_platform = "slack_upload"
            else:
                # URL submission — fetch via yt-dlp.
                try:
                    local_mp4 = url_fetch.fetch_to_local(url, tmp_path)
                except url_fetch.URLFetchError as exc:
                    terminal = exc.reason in url_fetch.TERMINAL_REASONS
                    state_prefix = SKIPPED_PREFIX if terminal else ERRORED_PREFIX
                    update_card(
                        channel_id, card["ts"],
                        f"{state_prefix}\n{url_fetch.format_card_text(exc)}",
                    )
                    return None
                origin_url = url
                origin_platform = url_fetch.origin_platform_for(url)
            duration = probe_duration_seconds(local_mp4)
            if duration > settings.reference_reels_max_duration_sec:
                update_card(
                    channel_id, card["ts"],
                    f"{SKIPPED_PREFIX}\nKeep clips under "
                    f"{settings.reference_reels_max_duration_sec}s. "
                    f"This was {int(duration)}s.",
                )
                return None
            s3_uri = upload_to_s3(local_mp4)
            transcript = transcribe_mp4(local_mp4)
            analysis = analyze(local_mp4, transcript)

        atom = compose_atom_from_analysis(
            slack_message_ts=parent_ts,
            slack_channel_id=channel_id,
            submitter_user_id=submitter_id,
            submitter_display_name=submitter_name,
            submitter_note=submitter_note,
            s3_uri=s3_uri,
            transcript=transcript,
            analysis=analysis,
            origin_url=origin_url,
            origin_platform=origin_platform,
        )

        vectors = embed_texts([f"{atom.title}\n\n{atom.body}"])
        atom.embedding = vectors[0]
        with brain_db.connect() as conn:
            brain_db.upsert_atom(conn, atom)

        head = (transcript.text or "").strip().split("\n")[0][:80] or "(silent clip)"
        update_card(
            channel_id, card["ts"],
            f"{INGESTED_PREFIX}\nAtom `{atom.id}`. Hook: \"{head}\"",
        )
        return atom.id

    except Exception as exc:
        update_card(
            channel_id, card["ts"],
            f"{ERRORED_PREFIX}\n{type(exc).__name__}: {str(exc)[:200]}\n"
            f"React 🔁 to retry.",
        )
        return None


# --- Driver ---------------------------------------------------------------

def run_once() -> dict[str, int]:
    channel_id = settings.slack_channel_references_id
    if not channel_id:
        print("[reference reels] SLACK_CHANNEL_REFERENCES_ID not set; skipping")
        return {"posted": 0, "ingested": 0}

    bot_user_id = fetch_bot_user_id()
    if not bot_user_id:
        print("[reference reels] could not resolve bot user id; skipping")
        return {"posted": 0, "ingested": 0}

    messages = fetch_recent_messages(channel_id)
    posted = 0
    ingested = 0
    for msg in messages:
        f = first_video_file(msg)
        url = url_fetch.find_supported_url(msg.get("text") or "") if not f else None
        if not f and not url:
            continue
        parent_ts = msg.get("ts")
        if not parent_ts:
            continue

        existing = _resolve_card(channel_id, parent_ts, bot_user_id)
        if existing is None:
            if f:
                size = f.get("size") or 0
                if size > settings.reference_reels_max_bytes:
                    continue
                if post_queued_card(channel_id, parent_ts, size):
                    posted += 1
            else:
                # URL submission — we don't know byte size up front, so the
                # max_bytes gate is bypassed (we still apply duration limits
                # after the fetch lands a local file). post_queued_card
                # omits the size clause when bytes is None.
                if post_queued_card(channel_id, parent_ts):
                    posted += 1
            continue

        try:
            atom_id = process_one(msg, channel_id, bot_user_id)
            if atom_id:
                ingested += 1
        except Exception as exc:
            print(f"[reference reels] unhandled error on {parent_ts}: {exc}")

    print(f"[reference reels] posted={posted} ingested={ingested}")
    return {"posted": posted, "ingested": ingested}


def main() -> None:
    run_once()


if __name__ == "__main__":
    main()
