"""List (and optionally delete) topic-card Slack messages in #content.

Usage:
  python scripts/delete_stale_topic_cards.py              # dry-run: list only
  python scripts/delete_stale_topic_cards.py --confirm    # actually delete

Filters to bot-posted messages whose fallback text starts with
'Topic card #' or 'Topic digest' within a configurable IST window
(default: today, 15:30-17:00 IST — captures the 16:00 scoring batch).
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import httpx

sys.path.insert(0, "src")
from content_factory.settings import settings

IST = ZoneInfo("Asia/Kolkata")
SLACK_HISTORY_URL = "https://slack.com/api/conversations.history"
SLACK_DELETE_URL = "https://slack.com/api/chat.delete"


def window_today_ist(start_hour: float, end_hour: float) -> tuple[float, float]:
    now = datetime.now(IST)
    today = now.date()

    def at(h: float) -> datetime:
        hh = int(h)
        mm = int(round((h - hh) * 60))
        return datetime.combine(today, datetime.min.time(), tzinfo=IST).replace(hour=hh, minute=mm)

    return at(start_hour).timestamp(), at(end_hour).timestamp()


def fetch_messages(channel_id: str, oldest: float, latest: float) -> list[dict]:
    with httpx.Client(timeout=20) as client:
        r = client.get(
            SLACK_HISTORY_URL,
            headers={"Authorization": f"Bearer {settings.slack_bot_token}"},
            params={
                "channel": channel_id,
                "oldest": str(oldest),
                "latest": str(latest),
                "limit": 200,
                "inclusive": "true",
            },
        )
        data = r.json()
    if not data.get("ok"):
        raise RuntimeError(f"conversations.history failed: {data.get('error')}")
    return data.get("messages", [])


def is_topic_card(msg: dict) -> bool:
    text = (msg.get("text") or "")
    if text.startswith("Topic card #") or text.startswith("Topic digest"):
        return True
    return False


def delete_message(channel_id: str, ts: str) -> tuple[bool, str]:
    with httpx.Client(timeout=10) as client:
        r = client.post(
            SLACK_DELETE_URL,
            headers={"Authorization": f"Bearer {settings.slack_bot_token}"},
            data={"channel": channel_id, "ts": ts},
        )
        data = r.json()
    return bool(data.get("ok")), str(data.get("error") or "")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--confirm", action="store_true", help="Actually delete (default: dry-run).")
    p.add_argument("--start", type=float, default=15.5, help="IST start hour (decimal).")
    p.add_argument("--end", type=float, default=17.0, help="IST end hour (decimal).")
    args = p.parse_args()

    channel_id = os.environ.get("SLACK_CHANNEL_CONTENT_ID") or ""
    if not channel_id:
        print("ERROR: no SLACK_CHANNEL_CONTENT_ID configured", file=sys.stderr)
        return 2
    if not settings.slack_bot_token:
        print("ERROR: no SLACK_BOT_TOKEN configured", file=sys.stderr)
        return 2

    oldest, latest = window_today_ist(args.start, args.end)
    print(f"window IST: {datetime.fromtimestamp(oldest, IST):%Y-%m-%d %H:%M} -> {datetime.fromtimestamp(latest, IST):%H:%M}")
    print(f"channel:    {channel_id}")

    msgs = fetch_messages(channel_id, oldest, latest)
    matches = [m for m in msgs if is_topic_card(m)]
    print(f"fetched {len(msgs)} msgs, matched {len(matches)}")
    print("-" * 60)
    for m in matches:
        ts = m.get("ts")
        text_preview = (m.get("text") or "")[:90]
        when = datetime.fromtimestamp(float(ts), IST).strftime("%H:%M:%S")
        print(f"  {when} IST  ts={ts}  {text_preview}")
    print("-" * 60)

    if not args.confirm:
        print("dry-run: pass --confirm to actually delete these.")
        return 0

    ok_count = 0
    for m in matches:
        ts = m.get("ts")
        ok, err = delete_message(channel_id, ts)
        if ok:
            ok_count += 1
            print(f"  deleted ts={ts}")
        else:
            print(f"  FAILED ts={ts}: {err}")
    print(f"deleted {ok_count}/{len(matches)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
