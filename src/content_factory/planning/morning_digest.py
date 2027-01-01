"""Daily content digest.

One Slack message that lists every row from the calendar for a given date —
every post going out, every shoot block, every operational beat. Posted to
#content with no @-mention; per-card ✅-react flow handles approvals.

Default firing pattern (since 2026-05-01): runs at 17:00 IST T-1 from
`packet_drafting_daily`, with `target_date = tomorrow`. The header reads
"Tomorrow's content — Sat 02 May" and each row notes whether a packet
sign-off card was already posted just above (by `daily_packet_runner`,
which fires immediately before this in the same job).

The earlier 06:30 IST T-0 firing was retired — getting tomorrow's content
tonight beats getting today's content morning-of, because reviewers can
look during the evening rather than racing the auto-publish window.

Run:
  python -m content_factory.planning.morning_digest
  python -m content_factory.planning.morning_digest --date 2026-05-02
  python -m content_factory.planning.morning_digest --dry-run
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any

from ..settings import REPO_ROOT
from .calendar_parser import (
    DEFAULT_CALENDAR_PATH,
    CalendarRow,
    parse_calendar,
    rows_on,
)

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def _channel_label(row: CalendarRow) -> str:
    """Prefer channel_raw because the parser's handle normalization maps
    one handle for both Substack Notes and IG rows,
    so handle alone is ambiguous."""
    ch = (row.channel_raw or "").lower().strip()
    if "substack" in ch and "notes" in ch:
        return "Substack Notes"
    if "substack" in ch:
        return "Substack"
    if "linkedin" in ch:
        return "LI personal" if "personal" in (row.handle or "") else "LI brand"
    if "instagram" in ch:
        return "Instagram"
    if ch in ("x", "twitter"):
        return "X personal" if "personal" in (row.handle or "") else "X brand"
    return row.channel_raw or row.handle or "—"


def _strip_md(s: str) -> str:
    return s.replace("**", "").replace("__", "")


_PACKET_STATE_ROOT = REPO_ROOT / "state" / "packets"


def _packet_blocks_for(target: date) -> list[dict[str, Any]]:
    """Return persisted packet state blocks for `target`. One file per H2 in
    the day's daily_packets/<date>.md. Empty list if the dir doesn't exist."""
    day_dir = _PACKET_STATE_ROOT / target.isoformat()
    if not day_dir.exists():
        return []
    out = []
    for p in sorted(day_dir.glob("*.json")):
        try:
            out.append(json.loads(p.read_text()))
        except Exception:
            log.warning("packet state file unreadable: %s", p)
    return out


def _packet_for_row(
    row: CalendarRow, packet_blocks: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Best-effort match a calendar row to a packet state block.

    The two surfaces don't share IDs — calendar rows come from the markdown
    table parser, packet blocks come from `daily_packets/<date>.md` H2
    sections. Match by channel substring (e.g. row.channel_raw='Instagram'
    vs packet h2 containing 'instagram'). Falls back to handle-substring
    when channel doesn't disambiguate."""
    ch = (row.channel_raw or "").lower()
    handle = (row.handle or "").lower()
    for blk in packet_blocks:
        h2 = (blk.get("h2_line") or "").lower()
        bch = (blk.get("channel") or "").lower()
        if ch and (ch in h2 or ch in bch):
            return blk
        if handle and handle in h2:
            return blk
    return None


def _format_row_line(
    row: CalendarRow, packet: dict[str, Any] | None = None
) -> str:
    when = row.slot_datetime.strftime("%H:%M IST") if row.slot_datetime else "no slot"
    label = _channel_label(row)
    fmt = _strip_md(row.format_raw or "—")
    brief = _strip_md((row.content or "").strip())
    if len(brief) > 180:
        brief = brief[:177].rstrip() + "…"
    if packet:
        suffix = f" · :white_check_mark: card above ({packet.get('status', '?')})"
    else:
        suffix = " · :information_source: no card (manual / non-publishable row)"
    return f"• *{when}* · {label} · _{fmt}_ — {brief}{suffix}"


def build_digest_blocks(
    target: date, *, framing: str = "today"
) -> tuple[list[dict[str, Any]], str, int]:
    """Return (blocks, fallback_text, row_count) for the given date.

    `framing` controls header copy:
      - "today"    → ":sunrise: Today's content — Fri 01 May"   (legacy / 6:30am)
      - "tomorrow" → ":next_day: Tomorrow's content — Sat 02 May" (5pm T-1)
    """
    all_rows = parse_calendar(DEFAULT_CALENDAR_PATH)
    today_rows = rows_on(target, all_rows)
    today_rows.sort(
        key=lambda r: (r.slot_datetime is None, r.slot_datetime or datetime.max)
    )

    title_word = "Tomorrow" if framing == "tomorrow" else "Today"
    icon = ":calendar:" if framing == "tomorrow" else ":sunrise:"

    if not today_rows:
        body = (
            f"{icon} *{title_word}'s content — {target:%a %d %b}* · "
            f"calendar is clear."
        )
        blocks: list[dict[str, Any]] = [
            {"type": "section", "text": {"type": "mrkdwn", "text": body}},
        ]
        fallback = f"{title_word}'s content {target:%a %d %b}: clear."
        return blocks, fallback, 0

    packet_blocks = _packet_blocks_for(target)
    packet_count = len(packet_blocks)

    header = (
        f"{icon} *{title_word}'s content — {target:%a %d %b}* · "
        f"{len(today_rows)} item{'s' if len(today_rows) != 1 else ''}"
    )

    # Surface calendar/packet drift loudly. If the daily packet has fewer
    # blocks than the calendar's publishable rows, packet cards are stale
    # and the team will be reviewing yesterday's plan.
    publishable = [r for r in today_rows if _is_publishable(r)]
    drift_warn = None
    if publishable and packet_count == 0:
        drift_warn = (
            f":warning: *No daily packet for {target:%Y-%m-%d}* — "
            f"{len(publishable)} publishable row(s) on the calendar but "
            f"`content_drafts/daily_packets/{target:%Y-%m-%d}.md` is missing "
            f"or empty. Cards above will not match the rows below."
        )
    elif publishable and packet_count < len(publishable):
        drift_warn = (
            f":warning: *Packet drift* — calendar has {len(publishable)} "
            f"publishable row(s), packet has {packet_count} block(s). "
            f"Some rows below have no card above."
        )

    body_text = "\n".join(
        _format_row_line(r, _packet_for_row(r, packet_blocks)) for r in today_rows
    )
    footer = (
        "_Cards above ↑ are the actual artwork + caption. "
        ":white_check_mark:-react on each to approve._"
    )

    blocks = [
        {"type": "section", "text": {"type": "mrkdwn", "text": header}},
    ]
    if drift_warn:
        blocks.append(
            {"type": "section", "text": {"type": "mrkdwn", "text": drift_warn}}
        )
    blocks.append(
        {"type": "section", "text": {"type": "mrkdwn", "text": body_text}}
    )
    blocks.append(
        {"type": "section", "text": {"type": "mrkdwn", "text": footer}}
    )

    fallback = (
        f"{title_word}'s content {target:%a %d %b}: "
        f"{len(today_rows)} item(s)."
    )
    return blocks, fallback, len(today_rows)


def _is_publishable(row: CalendarRow) -> bool:
    """Rows that should have a packet card. Excludes shoot blocks, research-
    corpus reviews, deadlines — anything where 'review on Slack and approve'
    isn't the workflow."""
    ch = (row.channel_raw or "").lower()
    fmt = (row.format_raw or "").lower()
    if any(k in ch for k in ("shoot", "30 days off", "research", "corpus")):
        return False
    if any(k in fmt for k in ("review", "shoot", "protagonist", "deadline")):
        return False
    return True


def run_once(
    target_date: date | None = None,
    *,
    framing: str = "today",
    dry_run: bool = False,
) -> dict[str, Any]:
    today = target_date or date.today()
    blocks, fallback, count = build_digest_blocks(today, framing=framing)

    summary: dict[str, Any] = {
        "date": today.isoformat(),
        "framing": framing,
        "row_count": count,
        "posted": False,
    }

    if dry_run:
        print(fallback)
        for b in blocks:
            print(b)
        summary["dry_run"] = True
        return summary

    try:
        from ..approval.slack_client import SlackClient

        ok = SlackClient().post_card(blocks=blocks, fallback_text=fallback)
        summary["posted"] = ok
    except Exception:
        log.exception("morning_digest: post failed")
    return summary


def _main() -> None:
    import argparse
    import json

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s · %(message)s"
    )
    p = argparse.ArgumentParser(description="Post the daily content digest.")
    p.add_argument("--date", default="", help="YYYY-MM-DD, default today")
    p.add_argument(
        "--framing", choices=["today", "tomorrow"], default="today",
        help="Header copy: 'today' for morning-of, 'tomorrow' for evening T-1.",
    )
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    target = datetime.strptime(args.date, "%Y-%m-%d").date() if args.date else None
    summary = run_once(
        target_date=target, framing=args.framing, dry_run=args.dry_run
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _main()
