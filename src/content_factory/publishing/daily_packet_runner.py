"""Daily packet runner — fires at T-24h.

For a given date, walks the packet, renders images, posts a sign-off card to
Slack `#content` with images attached, and persists `PacketState(drafted)` so
the auto-publish hook can pick it up once someone approves.

Idempotent: re-running the same date is safe — already-rendered images are
reused, already-posted Slack cards are not double-posted (state lookup).

The daily cron entry is whatever wakes this up at T-24h IST. For now, run by
hand:

    python -m content_factory.publishing.daily_packet_runner --date 2026-04-27

Or in a test loop:

    python -m content_factory.publishing.daily_packet_runner --date 2026-04-27 --dry-run

`--dry-run` parses + renders but does not post to Slack and does not persist
state — useful when iterating on imaging or copy.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import httpx

from .._shared_ssl import SHARED_SSL_CONTEXT
from ..imaging.daily_render import RenderedAsset, render_date
from ..settings import settings
from . import packet_state
from .packet_ingestor import PacketHeader, ParsedBlock, iter_posts_for_date, parse_packet
from .packet_state import PacketState

SLACK_POST_URL = "https://slack.com/api/chat.postMessage"

def run_for_date(date: str, *, dry_run: bool = False) -> int:
    """Run the daily flow for one packet date. Returns count of new packet
    cards posted.
    """
    repo_root = Path(__file__).resolve().parents[3]
    packet_path = repo_root / "content_drafts" / "daily_packets" / f"{date}.md"
    if not packet_path.exists():
        print(f"[daily_runner] no packet for {date}; nothing to do")
        return 0

    print(f"[daily_runner] running {date} (dry_run={dry_run})")

    # Render images for the day. This is idempotent at the file level — each
    # block writes to a deterministic filename.
    rendered = render_date(date)
    rendered_by_idx = {r.block_index: r for r in rendered}

    header, blocks = parse_packet(packet_path)

    new_cards = 0
    for idx, block in enumerate(blocks):
        from .packet_ingestor import to_post_spec

        spec = to_post_spec(block, date, packet_path, header=header)
        if not spec:
            print(f"  [{idx:02d}] {block.h2_line[:60]}: not routable, skipping")
            continue

        existing = packet_state.load(date, idx)
        if existing and existing.status != "drafted":
            print(f"  [{idx:02d}] already past drafted (status={existing.status}); skipping")
            continue
        if existing and existing.slack_ts:
            print(f"  [{idx:02d}] already waiting for approval in Slack; skipping")
            continue

        media_paths = rendered_by_idx.get(idx, RenderedAsset(idx, "", [])).image_paths

        # Every post gets a Slack card and waits for one ✅ from anyone in the
        # channel (see packet_signoff_poller).
        state = PacketState(
            date=date,
            block_index=idx,
            channel=spec.channel,
            h2_line=block.h2_line,
            scheduled_at_iso=spec.scheduled_at.isoformat(),
            body=spec.body,
            first_comment=spec.first_comment,
            media_paths=media_paths,
            reviewers_required=[],
            status="drafted",
        )

        if dry_run:
            print(f"  [{idx:02d}] DRY RUN — would persist drafted state with "
                  f"{len(media_paths)} image(s) and post an approval card")
            continue

        state.slack_ts = post_packet_card(state, block)
        if not state.slack_ts:
            # Stays `drafted` with no card, so it can't be published. Running
            # this date again retries the card.
            state.last_error = "Slack approval card failed"
        state.save()
        new_cards += 1
        print(f"  [{idx:02d}] drafted; " + (
            "waiting for approval in Slack" if state.slack_ts
            else "BLOCKED: approval card could not be posted"
        ))

    return new_cards


# ---- Slack card posting -----------------------------------------------------


def post_packet_card(state: PacketState, block: ParsedBlock) -> str | None:
    """Post the packet card to #content, with images uploaded to the thread.

    Card format: header + scheduled time + reviewer mentions + the body in a
    code block. Reviewers ✅-react on the parent card to approve. The
    packet_signoff_poller already understands ✅-on-bot-message as approval;
    we tag it with `[packet]` in the text so a future poller can filter
    packet cards distinct from the existing draft cards.
    """
    channel_id = _content_channel_id()
    gate_line = (
        "*Needs approval:* anyone here can react :white_check_mark: on this "
        "message. One is enough, and the post then goes out at the scheduled time."
    )

    text = (
        f"*[packet]* {state.h2_line}\n"
        f"*Scheduled for:* {_pretty_time(state.scheduled_at_iso)}\n"
        f"*Channel:* `{state.channel}`\n"
        f"{gate_line}"
    )

    headers = {
        "Authorization": f"Bearer {settings.slack_bot_token}",
        "Content-Type": "application/json; charset=utf-8",
    }
    with httpx.Client(timeout=20, verify=SHARED_SSL_CONTEXT) as client:
        r = client.post(
            SLACK_POST_URL,
            headers=headers,
            json={
                "channel": channel_id,
                "text": text,
                "unfurl_links": False,
                "unfurl_media": False,
            },
        )
        data = r.json()

    if not data.get("ok"):
        print(f"  [slack] packet card post failed: {data.get('error')}")
        return None

    parent_ts = data.get("ts")
    if not parent_ts:
        return None

    # Reply with the full body so reviewers can read without leaving Slack.
    _post_thread_reply(channel_id, parent_ts, f"*Body:*\n```\n{state.body[:38000]}\n```")
    if state.first_comment:
        _post_thread_reply(
            channel_id,
            parent_ts,
            f"*First comment (drops 30-60 min after publish):*\n```\n{state.first_comment[:5000]}\n```",
        )

    # Upload media to the thread so reviewers see the visual when reviewing.
    # Skip dry-run sentinels (.txt files written by REELS_DRY_RUN=1) — Slack
    # rejects empty content-types and the file is meaningless to a reviewer.
    for media_path in state.media_paths:
        if media_path.lower().endswith(".txt"):
            continue
        _upload_media_to_thread(channel_id, parent_ts, media_path)

    return parent_ts


def _post_thread_reply(channel_id: str, parent_ts: str, text: str) -> None:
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


_MEDIA_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
}


def _upload_media_to_thread(channel_id: str, parent_ts: str, media_path: str) -> None:
    """Upload one image OR video to a Slack thread via the 3-step external API.

    Slack's files.getUploadURLExternal accepts any binary; the PUT must carry
    the correct content-type so Slack can preview-render videos inline (MP4
    Reel previews matter for the reviewer's spot-check).
    """
    path = Path(media_path)
    if not path.exists():
        print(f"  [slack] media not found: {media_path}")
        return

    mime = _MEDIA_MIME.get(path.suffix.lower(), "application/octet-stream")
    auth = {"Authorization": f"Bearer {settings.slack_bot_token}"}
    file_bytes = path.read_bytes()

    try:
        with httpx.Client(timeout=60, verify=SHARED_SSL_CONTEXT) as client:
            r1 = client.get(
                "https://slack.com/api/files.getUploadURLExternal",
                headers=auth,
                params={"filename": path.name, "length": len(file_bytes)},
            )
            d1 = r1.json()
            if not d1.get("ok"):
                print(f"  [slack] getUploadURL failed: {d1.get('error')}")
                return
            upload_url = d1["upload_url"]
            file_id = d1["file_id"]

            r2 = client.post(
                upload_url, content=file_bytes, headers={"Content-Type": mime},
            )
            if r2.status_code not in (200, 201):
                print(f"  [slack] PUT failed: {r2.status_code}")
                return

            r3 = client.post(
                "https://slack.com/api/files.completeUploadExternal",
                headers={**auth, "Content-Type": "application/json; charset=utf-8"},
                json={
                    "files": [{"id": file_id, "title": path.name}],
                    "channel_id": channel_id,
                    "thread_ts": parent_ts,
                },
            )
            d3 = r3.json()
            if not d3.get("ok"):
                print(f"  [slack] completeUpload failed: {d3.get('error')}")
    except Exception as exc:
        print(f"  [slack] image upload error: {exc}")


def _content_channel_id() -> str:
    """Resolve `#content` Slack channel ID. Falls back to env override."""
    return os.environ.get("SLACK_CHANNEL_CONTENT_ID") or ""


def _pretty_time(iso: str) -> str:
    """Render an ISO datetime as a human-friendly IST line for Slack."""
    from datetime import datetime
    try:
        dt = datetime.fromisoformat(iso)
        return dt.strftime("%a %d %b, %H:%M IST")
    except Exception:
        return iso


# ---- CLI --------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description="Daily packet runner: render + Slack-post a date's packet.")
    p.add_argument("--date", required=True, help="Packet date, e.g. 2026-04-27")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Render images but do not post to Slack and do not persist state.",
    )
    args = p.parse_args()
    n = run_for_date(args.date, dry_run=args.dry_run)
    print(f"\n[daily_runner] {n} new packet card(s) posted to #content")


if __name__ == "__main__":
    main()
