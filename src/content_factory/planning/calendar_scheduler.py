"""Daily calendar → review-ready Slack packets.

Runs once per day as a batch:
  1. Parse the 15-day calendar markdown.
  2. Filter to draftable rows for today.
  3. For each row: call draft_from_brief, post a packet card to #content.
  4. Persist an idempotency state file so re-runs in the same day don't double-post.

The packet card is the review surface: copy + image arrive in #content, get
✅-reacted by reviewers, and the packet sign-off poller pushes the approved
post to Postiz. The header carries "scheduled for HH:MM IST" so anyone
spot-checking knows when it goes live.

Run:
  python -m content_factory.planning.calendar_scheduler
  python -m content_factory.planning.calendar_scheduler --date 2026-04-29
  python -m content_factory.planning.calendar_scheduler --dry-run       # no Slack, no state write
  python -m content_factory.planning.calendar_scheduler --force          # re-run even if state exists
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any

from ..drafting.draft_from_brief import DraftResult, draft_from_brief
from .calendar_parser import (
    DEFAULT_CALENDAR_PATH,
    CalendarRow,
    draftable_rows,
    parse_calendar,
    rows_on,
)

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
STATE_DIR = REPO_ROOT / "state" / "calendar_scheduler"


# ---------------------------------------------------------------------------
# Public entrypoint (called by ops/scheduler.py cron)
# ---------------------------------------------------------------------------


def run_once(
    *,
    target_date: date | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Generate all packets for `target_date` (default: today IST).

    Returns a summary dict:
      { "date", "rows_found", "rows_drafted", "rows_skipped",
        "rows_posted", "rows_errored", "low_confidence_count",
        "skipped_reason_counts" }

    Never raises — errors per-row are logged and counted.
    """
    today = target_date or _today_ist()
    all_rows = parse_calendar(DEFAULT_CALENDAR_PATH)
    rows = draftable_rows(rows_on(today, all_rows))

    summary: dict[str, Any] = {
        "date": today.isoformat(),
        "rows_found": len(rows_on(today, all_rows)),
        "rows_drafted": 0,
        "rows_skipped": 0,
        "rows_posted": 0,
        "rows_errored": 0,
        "low_confidence_count": 0,
        "skipped_reason_counts": {},
    }

    if not rows:
        log.info("calendar_scheduler: no draftable rows for %s", today)
        _maybe_notify_silent_run(today, dry_run)
        return summary

    state = _load_state(today) if not force else {}
    if not force and state:
        log.info(
            "calendar_scheduler: state exists for %s (%d processed); pass --force to re-run",
            today,
            len(state.get("rows", [])),
        )
        summary["rows_skipped"] = len(rows)
        summary["skipped_reason_counts"]["already_processed_today"] = len(rows)
        return summary

    processed: list[dict[str, Any]] = []
    for row in rows:
        row_key = _row_key(row)
        try:
            result = draft_from_brief(
                handle=row.handle,
                format_key=row.format_key,
                template=row.template,
                brief=row.content,
            )
        except NotImplementedError as e:
            log.warning("calendar_scheduler: skipping %s — %s", row_key, e)
            summary["rows_skipped"] += 1
            summary["skipped_reason_counts"]["no_channel_config"] = (
                summary["skipped_reason_counts"].get("no_channel_config", 0) + 1
            )
            processed.append({"row_key": row_key, "status": "skipped_no_config"})
            continue
        except Exception:
            log.exception("calendar_scheduler: drafting failed for %s", row_key)
            summary["rows_errored"] += 1
            processed.append({"row_key": row_key, "status": "errored"})
            continue

        summary["rows_drafted"] += 1
        if result.confidence == "low":
            summary["low_confidence_count"] += 1

        packet = build_slack_packet(row, result)
        if dry_run:
            print(f"\n=== DRY-RUN packet for {row_key} ===")
            print(
                f"confidence={result.confidence} "
                f"redrafts={result.redraft_attempts} "
                f"hard_strips={result.hard_strips}"
            )
            print(packet["fallback"])
            print("----")
        else:
            ok = _post_packet(packet)
            if ok:
                summary["rows_posted"] += 1
                processed.append(
                    {
                        "row_key": row_key,
                        "status": "posted",
                        "confidence": result.confidence,
                    }
                )
            else:
                summary["rows_errored"] += 1
                processed.append({"row_key": row_key, "status": "post_failed"})

    if not dry_run:
        _save_state(
            today,
            {
                "generated_at": datetime.utcnow().isoformat() + "Z",
                "summary": summary,
                "rows": processed,
            },
        )
        _post_run_summary(today, summary, processed)

    return summary


def _post_run_summary(day: date, summary: dict[str, Any], processed: list[dict[str, Any]]) -> None:
    """Post a short run summary to #content so nobody has to watch logs."""
    drafted = summary["rows_drafted"]
    posted = summary["rows_posted"]
    skipped = summary["rows_skipped"]
    errored = summary["rows_errored"]
    low_conf = summary["low_confidence_count"]

    emoji = ":white_check_mark:" if errored == 0 and low_conf == 0 else ":warning:"
    lines = [
        f"{emoji} _calendar scheduler_ · *{day:%a %d %b}*",
        f"posted {posted} · drafted {drafted} · skipped {skipped} · errored {errored} · low-confidence {low_conf}",
    ]
    if summary.get("skipped_reason_counts"):
        reasons = ", ".join(f"{k}={v}" for k, v in summary["skipped_reason_counts"].items())
        lines.append(f"skip reasons: {reasons}")
    if low_conf:
        low_rows = [r["row_key"] for r in processed if r.get("confidence") == "low"]
        if low_rows:
            lines.append("low-confidence rows: " + ", ".join(low_rows))

    try:
        from ..approval.slack_client import SlackClient

        SlackClient().post_card(
            blocks=[{"type": "section", "text": {"type": "mrkdwn", "text": "\n".join(lines)}}],
            fallback_text="\n".join(lines),
        )
    except Exception:
        log.exception("failed to post run summary")


# ---------------------------------------------------------------------------
# Packet assembly (matches the `packet:` contract in channels/linkedin.yaml)
# ---------------------------------------------------------------------------


def build_slack_packet(row: CalendarRow, result: DraftResult) -> dict[str, Any]:
    """Build the review packet card for one row. Returns {blocks, fallback}."""
    slot_str = (
        row.slot_datetime.strftime("%H:%M IST, %a %d %b")
        if row.slot_datetime
        else f"{row.date:%a %d %b} (time TBD)"
    )
    handle_label = _handle_label(row.handle)
    header = f"*{handle_label}* — scheduled for *{slot_str}* (auto-publish via Postiz)"

    body = result.draft
    confidence_note = ""
    if result.confidence == "low":
        confidence_note = "\n\n:warning: Low confidence — voice rules still violated after redrafts. Review before posting."
    elif result.confidence == "medium":
        confidence_note = "\n\n_Medium confidence — some voice rules were auto-fixed. Quick read-through recommended._"

    # Block Kit layout: header, then body in a mrkdwn block, then reminders.
    # The 3000-char-per-block limit is the one constraint to watch.
    # We slice the body into 2500-char chunks if needed.
    blocks: list[dict[str, Any]] = [
        {"type": "section", "text": {"type": "mrkdwn", "text": header}},
        {"type": "divider"},
    ]
    for chunk in _chunks(body, 2500):
        blocks.append(
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"```{chunk}```"},
            }
        )
    blocks.append(
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": ":eyes: Spot-check the copy + image, react :white_check_mark: "
                    "to approve. Postiz auto-publishes once all required reviewers sign off.",
                },
            ],
        }
    )
    if confidence_note:
        blocks.append(
            {
                "type": "context",
                "elements": [{"type": "mrkdwn", "text": confidence_note.strip()}],
            }
        )

    fallback = f"{header}\n\n{body}"
    return {"blocks": blocks, "fallback": fallback}


def _handle_label(handle: str) -> str:
    return {
        "linkedin_brand": "LinkedIn page",
        "linkedin_personal": "LinkedIn personal",
        "substack_brand": "Substack",
        "substack_personal": "Substack personal",
        "instagram_brand": "Instagram",
        "x_personal": "X personal",
        "x_brand": "X",
    }.get(handle, handle)


def _chunks(text: str, size: int) -> list[str]:
    if not text:
        return [""]
    return [text[i : i + size] for i in range(0, len(text), size)]


# ---------------------------------------------------------------------------
# Slack post + silent-run notifier
# ---------------------------------------------------------------------------


def _post_packet(packet: dict[str, Any]) -> bool:
    from ..approval.slack_client import SlackClient

    return SlackClient().post_card(blocks=packet["blocks"], fallback_text=packet["fallback"])


def _maybe_notify_silent_run(day: date, dry_run: bool) -> None:
    """Tell #content if a cron produced nothing."""
    if dry_run:
        log.info("dry-run: would notify #content of empty calendar run for %s", day)
        return
    try:
        from ..approval.slack_client import SlackClient

        SlackClient().post_card(
            blocks=[
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": (
                            f":calendar: _calendar scheduler_ — no draftable rows "
                            f"for *{day:%a %d %b}*. Check the calendar if this is unexpected."
                        ),
                    },
                }
            ],
            fallback_text=f"calendar scheduler: no draftable rows for {day}",
        )
    except Exception:
        log.exception("failed to notify empty run")


# ---------------------------------------------------------------------------
# Idempotency state
# ---------------------------------------------------------------------------


def _state_path(day: date) -> Path:
    return STATE_DIR / f"{day.isoformat()}.json"


def _load_state(day: date) -> dict[str, Any]:
    p = _state_path(day)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return {}


def _save_state(day: date, data: dict[str, Any]) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    _state_path(day).write_text(json.dumps(data, indent=2, default=str))


def _row_key(row: CalendarRow) -> str:
    """Stable identifier for a calendar row (date + handle + hash of brief)."""
    h = hashlib.sha1(row.content.encode("utf-8")).hexdigest()[:8]
    return f"{row.date.isoformat()}/{row.handle}/{h}"


def _today_ist() -> date:
    """IST calendar day. We don't care about exact IST offset — the cron
    runs at 06:00 server time and the server is configured to IST in prod."""
    return date.today()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main() -> None:
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s · %(message)s",
    )

    p = argparse.ArgumentParser()
    p.add_argument("--date", default="", help="YYYY-MM-DD, default today")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true", help="Re-run even if state exists")
    args = p.parse_args()

    target = datetime.strptime(args.date, "%Y-%m-%d").date() if args.date else None
    summary = run_once(target_date=target, dry_run=args.dry_run, force=args.force)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _main()
