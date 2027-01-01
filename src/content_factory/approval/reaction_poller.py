"""Slack reaction poller.

Scans #content for reactions on topic cards and draft cards, and routes them.

Topic cards:
  ✅ white_check_mark → approve topic, trigger drafting, mark topic_approval decided
  🔁 repeat / arrows_counterclockwise → regenerate the angle (Phase 2, stub for now)
  ❌ x / no_entry → reject, mark decision=reject

Draft cards:
  ✅ white_check_mark → approve draft, mark decision=approve (Postiz publish is a
                        separate step, wired later)
  🔁 repeat → redraft with a threaded note (the poller doesn't yet read the note;
              Phase 2 will)
  ❌ x → kill draft, mark decision=kill

Run one-shot:
  python -m content_factory.approval.reaction_poller
Or schedule via apscheduler / cron every 2 minutes.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from .._shared_ssl import SHARED_SSL_CONTEXT
from ..brain import db as brain_db
from ..settings import settings

SLACK_REACTIONS_GET = "https://slack.com/api/reactions.get"
SLACK_REPLIES_URL = "https://slack.com/api/conversations.replies"
SLACK_POST_URL = "https://slack.com/api/chat.postMessage"

APPROVE_EMOJIS = {"white_check_mark", "heavy_check_mark", "thumbsup", "+1"}
REDRAFT_EMOJIS = {"arrows_counterclockwise", "repeat", "leftwards_arrow_with_hook"}
REJECT_EMOJIS = {"x", "no_entry", "no_entry_sign", "thumbsdown", "-1"}

IST = ZoneInfo("Asia/Kolkata")
# Target posting hour (IST) — mid-morning weekday suits most audiences.
PUBLISH_TARGET_HOUR_IST = 10
# Minimum lead time so Postiz has a realistic window to schedule the post.
PUBLISH_MIN_LEAD_HOURS = 2


def _bot_headers() -> dict[str, str]:
    # Only Authorization — let httpx set Content-Type from the body kwarg.
    # Pinning Content-Type: application/json here breaks form-encoded (data=)
    # calls like reactions.get / conversations.replies: Slack reads the body
    # as JSON based on the header, fails to find the params, returns
    # no_item_specified. Observed 2026-04-22: every approve poll silently
    # returned [] because of this mismatch.
    return {"Authorization": f"Bearer {settings.slack_bot_token}"}


def fetch_reactions(channel_id: str, ts: str) -> list[dict[str, Any]]:
    """Fetch current reactions on a single message."""
    with httpx.Client(timeout=15, verify=SHARED_SSL_CONTEXT) as client:
        r = client.post(
            SLACK_REACTIONS_GET,
            headers=_bot_headers(),
            data={"channel": channel_id, "timestamp": ts, "full": "true"},
        )
        data = r.json()
    if not data.get("ok"):
        return []
    message = data.get("message", {})
    return message.get("reactions", []) or []


def fetch_human_thread_notes(channel_id: str, parent_ts: str) -> list[str]:
    """Return the text of every non-bot reply in a draft thread.

    Used when a 🔁 reaction fires on a draft: we want to concatenate the
    reviewer's threaded feedback and pass it into the redraft prompt.
    """
    with httpx.Client(timeout=20, verify=SHARED_SSL_CONTEXT) as client:
        r = client.post(
            SLACK_REPLIES_URL,
            headers=_bot_headers(),
            data={"channel": channel_id, "ts": parent_ts, "limit": "50"},
        )
        data = r.json()
    if not data.get("ok"):
        return []
    notes: list[str] = []
    for m in data.get("messages", []):
        # Skip the parent card itself
        if m.get("ts") == parent_ts:
            continue
        # Skip bot messages (draft body attachment, sign-off requests from our bot)
        if m.get("bot_id") or m.get("app_id"):
            continue
        text = (m.get("text") or "").strip()
        if text:
            notes.append(text)
    return notes


def _classify_reactions(reactions: list[dict[str, Any]]) -> str | None:
    """Return 'approve' | 'redraft' | 'reject' | None based on what's present.

    If multiple signals are present, approve wins over redraft wins over reject
    (since we want deliberate approvals to be decisive).
    """
    names = {r.get("name", "") for r in reactions}
    if names & APPROVE_EMOJIS:
        return "approve"
    if names & REDRAFT_EMOJIS:
        return "redraft"
    if names & REJECT_EMOJIS:
        return "reject"
    return None


def _approver_user_id(reactions: list[dict[str, Any]]) -> str | None:
    for r in reactions:
        if r.get("name") in APPROVE_EMOJIS:
            users = r.get("users") or []
            if users:
                return users[0]
    return None


def _suggest_publish_slot(
    now: datetime | None = None,
    busy_dates: set[date] | None = None,
) -> datetime:
    """Next Mon–Fri 10:00 IST slot that's at least PUBLISH_MIN_LEAD_HOURS out.

    Skips any weekday whose IST date is already in `busy_dates` — enforces one
    post per weekday (5/week cap) so two same-day approvals don't get pointed
    at the same slot.
    """
    busy_dates = busy_dates or set()
    now = now or datetime.now(IST)
    now = now.astimezone(IST)
    candidate = now.replace(hour=PUBLISH_TARGET_HOUR_IST, minute=0, second=0, microsecond=0)
    if candidate < now + timedelta(hours=PUBLISH_MIN_LEAD_HOURS):
        candidate = candidate + timedelta(days=1)
    while candidate.weekday() >= 5 or candidate.date() in busy_dates:
        candidate = candidate + timedelta(days=1)
    return candidate


def _fetch_busy_publish_dates() -> set[date]:
    """IST dates already taken by an unpublished draft with a suggested slot.

    We treat any draft with scheduled_at set but published_at NULL as holding
    that weekday — the one-post-per-weekday rule.
    """
    busy: set[date] = set()
    today = datetime.now(IST).date()
    with brain_db.connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT scheduled_at
                  FROM drafts
                 WHERE scheduled_at IS NOT NULL
                   AND published_at IS NULL
                """,
            )
            for (scheduled_at,) in cur.fetchall():
                if scheduled_at is None:
                    continue
                d = scheduled_at.astimezone(IST).date()
                if d >= today:
                    busy.add(d)
    return busy


def _post_publish_handoff(channel_id: str, draft: dict[str, Any]) -> None:
    """After approve on a draft, record the suggested slot and post a status
    update in the thread. Postiz auto-publishes — no human handoff needed."""
    parent_ts = draft.get("slack_ts")
    if not parent_ts:
        return
    busy = _fetch_busy_publish_dates()
    slot = _suggest_publish_slot(busy_dates=busy)
    slot_str = slot.strftime("%a %d %b, %H:%M IST")
    draft_id = draft.get("id")
    if draft_id:
        with brain_db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE drafts SET scheduled_at = %s WHERE id = %s",
                    (slot, draft_id),
                )
    title = draft.get("title") or "(untitled)"
    text = (
        f"🚀 *Approved — scheduled via Postiz:* {title}\n\n"
        f"Slot: *{slot_str}* (weekday mid-morning is the LinkedIn sweet spot)."
    )
    try:
        with httpx.Client(timeout=15, verify=SHARED_SSL_CONTEXT) as client:
            r = client.post(
                SLACK_POST_URL,
                headers=_bot_headers(),
                json={
                    "channel": channel_id,
                    "thread_ts": parent_ts,
                    "text": text,
                    "unfurl_links": False,
                },
            )
            data = r.json()
        if not data.get("ok"):
            print(f"  [reaction poller] publish handoff post failed: {data.get('error')}")
    except Exception as exc:
        print(f"  [reaction poller] publish handoff post errored: {exc}")



# ---- Topic-card handling ----

def process_pending_topic_approvals(channel_id: str) -> int:
    """Check reactions on all pending topic cards; trigger drafting on approve.

    Returns the number of approvals processed.
    """
    from ..drafting.run_draft import run_draft_flow

    with brain_db.connect() as conn:
        pending = brain_db.fetch_pending_topic_approvals(conn)

    if not pending:
        return 0

    processed = 0
    for approval in pending:
        ts = approval.get("slack_ts")
        if not ts:
            continue
        try:
            reactions = fetch_reactions(channel_id, ts)
        except Exception as exc:
            print(f"[reaction poller] fetch_reactions failed for topic approval {approval['id'][:12]} ts={ts}: {exc}")
            continue
        signal = _classify_reactions(reactions)
        if signal is None:
            continue

        atom_id = approval["atom_id"]
        angle = approval.get("final_angle") or approval.get("suggested_angle") or ""
        template = approval.get("recommended_template") or "contrarian_reframe"
        best_channel = approval.get("best_channel") or "linkedin"
        channel_for_draft = "linkedin_brand" if best_channel == "linkedin" else (
            "x_personal" if best_channel == "x" else "linkedin_brand"
        )

        if signal == "approve":
            print(f"[reaction poller] approve on topic ts={ts} atom={atom_id}")
            with brain_db.connect() as conn:
                brain_db.mark_topic_approval_decision(
                    conn, approval_id=approval["id"], decision="approve"
                )
            # Strip em dashes from angle before passing to drafting
            safe_angle = angle.replace("—", ",").replace("–", ",")
            run_draft_flow(
                atom_id=atom_id,
                angle=safe_angle,
                channel=channel_for_draft,
                template=template,
                topic_approval_id=approval["id"],
            )
            processed += 1
        elif signal == "reject":
            print(f"[reaction poller] reject on topic ts={ts}")
            with brain_db.connect() as conn:
                brain_db.mark_topic_approval_decision(
                    conn, approval_id=approval["id"], decision="reject"
                )
            processed += 1
        elif signal == "redraft":
            print(f"[reaction poller] regenerate signal on topic ts={ts} — not yet implemented (Phase 2)")
    return processed


# ---- Draft-card handling ----

def process_pending_drafts(channel_id: str) -> int:
    """Check reactions on pending drafts; record decision.

    Each per-draft Slack call is wrapped in try/except so a transient
    network blip on one draft doesn't kill the whole poller cycle.
    Bug observed 2026-04-16 14:33 IST: a single slow Slack reactions.get
    call hit the 15s read timeout and aborted the whole cycle, leaving
    other drafts unchecked.
    """
    with brain_db.connect() as conn:
        pending = brain_db.fetch_pending_drafts(conn)

    if not pending:
        return 0

    processed = 0
    for draft in pending:
        ts = draft.get("slack_ts")
        if not ts:
            continue
        try:
            reactions = fetch_reactions(channel_id, ts)
        except Exception as exc:
            print(f"[reaction poller] fetch_reactions failed for draft {draft['id'][:12]} ts={ts}: {exc}")
            continue
        signal = _classify_reactions(reactions)
        if signal is None:
            continue

        if signal == "approve":
            print(f"[reaction poller] approve on draft ts={ts} id={draft['id']}")
            with brain_db.connect() as conn:
                brain_db.mark_draft_decision(
                    conn, draft_id=draft["id"], decision="approve"
                )
            _post_publish_handoff(channel_id, draft)
            # Phase 2: once Postiz is wired, auto-schedule here
            processed += 1
        elif signal == "reject":
            print(f"[reaction poller] kill on draft ts={ts} id={draft['id']}")
            with brain_db.connect() as conn:
                brain_db.mark_draft_decision(
                    conn, draft_id=draft["id"], decision="kill"
                )
            processed += 1
        elif signal == "redraft":
            print(f"[reaction poller] redraft on draft ts={ts}, reading thread notes...")
            notes = fetch_human_thread_notes(channel_id, ts)
            if not notes:
                print(f"  [warn] no human thread notes found, redrafting without feedback")
                human_note = ""
            else:
                human_note = "\n\n".join(notes)
                print(f"  found {len(notes)} note(s), passing to drafter")

            # Look up the topic_approval so we can re-run the draft flow
            with brain_db.connect() as conn:
                cur = conn.cursor()
                cur.execute(
                    "SELECT d.topic_approval_id, d.template, ta.final_angle, s.atom_id "
                    "FROM drafts d "
                    "JOIN topic_approvals ta ON ta.id = d.topic_approval_id "
                    "JOIN atom_scores s ON s.id = ta.score_id "
                    "WHERE d.id = %s",
                    (draft["id"],),
                )
                row = cur.fetchone()
                if not row:
                    print(f"  [warn] could not resolve topic/atom for draft {draft['id']}")
                    continue
                topic_approval_id, template, final_angle, atom_id = row

            # Mark the current draft as redraft so the poller doesn't loop
            with brain_db.connect() as conn:
                brain_db.mark_draft_decision(
                    conn, draft_id=draft["id"], decision="redraft", note=human_note[:500],
                )

            # Fire a new draft with human feedback injected
            from ..drafting.run_draft import run_draft_flow
            safe_angle = (final_angle or "").replace("—", ",").replace("–", ",")
            run_draft_flow(
                atom_id=atom_id,
                angle=safe_angle,
                channel=draft.get("channel", "linkedin_brand"),
                template=template or "contrarian_reframe",
                topic_approval_id=topic_approval_id,
                human_redraft_note=human_note,
            )
            processed += 1

    return processed


def run_once() -> None:
    import os
    channel_id = os.environ.get("SLACK_CHANNEL_CONTENT_ID") or ""

    with brain_db.connect() as conn:
        pending_topics = brain_db.fetch_pending_topic_approvals(conn)
        pending_drafts = brain_db.fetch_pending_drafts(conn)

    print(
        f"[reaction poller] polling {channel_id}: "
        f"{len(pending_topics)} topic(s), {len(pending_drafts)} draft(s) pending"
    )

    topics_done = process_pending_topic_approvals(channel_id)
    drafts_done = process_pending_drafts(channel_id)

    print(f"[reaction poller] actions: {topics_done} topic(s), {drafts_done} draft(s)")


def main() -> None:
    run_once()


if __name__ == "__main__":
    main()
