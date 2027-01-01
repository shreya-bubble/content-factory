"""Bot-mention poller — Slack `@bot` is now a first-class trigger.

Why this exists: emoji reactions work but feel like a hack to humans.
Tagging the bot in a thread is the natural Slack idiom, and feedback that
comes with the tag is much more useful than a re-run with no signal.
Ideas left without an answer stop people from sharing more.

Four surfaces handled in one polling pass:

  1. `#content-briefs` — any new message that mentions the bot gets a
     short LLM-generated read-back ("Got it — <one-liner>. Will surface
     it in the next scoring run."). The briefs poller still ingests the
     message itself; this one just makes the channel feel responsive.

  2. Draft threads in `#content` — for every draft posted in the last 7
     days, fetch thread replies, find new bot-mentions, and route by
     simple keyword sniff:
       - mention contains image|picture|photo|visual|art|aesthetic|illustration|graphic
         → image-only regen, with the mention text as steering feedback
       - otherwise → text redraft via the same code path the 🔁 reaction uses
     Bot replies briefly so the reviewer sees acknowledgment.

  3. Non-draft bot-posted threads in `#content` — one-shot scripts
     (consent briefs, kickoff posts, footage audits) also post top-level
     messages that invite replies. Without this surface, teammates who
     @-tagged the bot in those threads got silence. For every bot-posted
     parent message in the last 72h that isn't already tracked as a
     draft, we scan the thread for @-mentions and feed (parent + thread
     history + mention) to Claude to compose a substantive in-context
     reply — not a canned ack. If the teammate asked a question, Claude
     answers it; if they reported status, Claude confirms and names the
     next action; if information is missing, Claude says what it needs.

  4. Top-level user messages in `#content` — a teammate posting a
     question top-level in #content (not in any thread, not on a bot
     post) used to fall through every other surface.
     For each new top-level user message that @-mentions the bot, we
     compose a substantive Claude-powered reply in-thread, then track
     the parent so subsequent @-mentions in that thread also get
     answered (mirror of surface 3 with user-posted parents).

State / safety:
  - Per-surface last-seen ts in /tmp/content_factory_mention_seen.json so we
    don't re-process messages on every tick.
  - Bot's own messages filtered out (loop safety).
  - Per-draft regen throttle (10 min) so a fast back-and-forth doesn't
    burn tokens on duplicate calls.
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

from .. import brand
from .._shared_ssl import SHARED_SSL_CONTEXT
from ..brain import db as brain_db
from ..settings import CONFIG_DIR, settings
from .regenerate_image import regenerate_image_for_draft

SLACK_HISTORY_URL = "https://slack.com/api/conversations.history"
SLACK_REPLIES_URL = "https://slack.com/api/conversations.replies"
SLACK_POST_URL = "https://slack.com/api/chat.postMessage"

# Your Slack bot's own user ID. Until it is set in .env the bot ignores mentions.
BOT_USER_ID = os.environ.get("SLACK_BOT_USER_ID", "").strip()
BOT_MENTION = f"<@{BOT_USER_ID}>"


def _load_do_not_reply_user_ids() -> frozenset[str]:
    """Slack user IDs the bot must ignore (from team.yaml `bot_do_not_reply`).

    Without this guard the mention_poller keeps generating substantive
    replies to anyone who @-tags it, which is the wrong shape for users
    who are no longer in the publishing loop.
    """
    team_path = CONFIG_DIR / "team.yaml"
    try:
        data = yaml.safe_load(team_path.read_text()) or {}
    except FileNotFoundError:
        return frozenset()
    keys = set(data.get("bot_do_not_reply") or [])
    if not keys:
        return frozenset()
    user_ids: set[str] = set()
    for person in data.get("team") or []:
        if person.get("key") in keys and person.get("slack_user_id"):
            user_ids.add(person["slack_user_id"])
    return frozenset(user_ids)


DO_NOT_REPLY_USER_IDS = _load_do_not_reply_user_ids()

CONTENT_CHANNEL_ID = os.environ.get("SLACK_CHANNEL_CONTENT_ID") or ""
BRIEFS_CHANNEL_ID = os.environ.get("SLACK_CHANNEL_BRIEFS_ID") or ""

STATE_PATH = Path("/tmp/content_factory_mention_seen.json")

# Keywords that route a draft-thread mention to image-only regen.
IMAGE_INTENT_RE = re.compile(
    r"\b(image|picture|photo|photograph|visual|aesthetic|illustration|graphic|art(work)?)\b",
    re.IGNORECASE,
)

# Phrase patterns that route a draft-thread mention to a rationale answer
# instead of a redraft. The reviewer wants context, not a new draft. Phrase-
# anchored (not single-word "why") so normal feedback like "why is this so
# generic" still gets routed to the redraft path.
RATIONALE_INTENT_RE = re.compile(
    r"\b("
    # "why this topic" / "why that angle" / "why did we" — but NOT
    # "why is this so dry" (that's redraft feedback). "is"/"are" excluded
    # because they pair with negative adjectives more often than rationale
    # questions.
    r"why (?:this|that|did) "
    r"|why we (?:picked|chose)"
    r"|how come"
    r"|what made you"
    r"|rationale"
    r"|reasoning"
    r"|the thinking behind"
    r"|background on (?:this|that)"
    r"|explain (?:why|the choice|the pick|the call)"
    r")\b",
    re.IGNORECASE,
)

# Per-draft regen cooldown (seconds). Stops a fast back-and-forth from
# burning tokens — the reviewer can still send more feedback, it just
# won't fire a new image until this cools.
REGEN_COOLDOWN_S = 10 * 60

# How far back to look for draft threads we should poll for mentions.
DRAFT_THREAD_LOOKBACK_HOURS = 24 * 7

# How far back conversations.history scans for bot-posted parent messages
# in #content (surface 3). Short-ish because threads older than a few days
# rarely get new replies, and every extra hour is extra API calls per tick.
BOT_THREAD_LOOKBACK_HOURS = 72


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

def _load_state() -> dict[str, Any]:
    try:
        return json.loads(STATE_PATH.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_state(state: dict[str, Any]) -> None:
    STATE_PATH.write_text(json.dumps(state))


# ---------------------------------------------------------------------------
# Slack helpers
# ---------------------------------------------------------------------------

def _bot_headers() -> dict[str, str]:
    # Authorization only — httpx derives Content-Type from the body kwarg
    # (data= → form, json= → JSON). Pinning application/json here breaks
    # form-encoded calls like conversations.replies (Slack returns
    # no_item_specified). See project_bot_headers_ct_bug memory.
    return {"Authorization": f"Bearer {settings.slack_bot_token}"}


def _post_thread_reply(channel_id: str, thread_ts: str, text: str) -> str | None:
    with httpx.Client(timeout=15, verify=SHARED_SSL_CONTEXT) as client:
        r = client.post(
            SLACK_POST_URL,
            headers=_bot_headers(),
            json={
                "channel": channel_id,
                "thread_ts": thread_ts,
                "text": text,
                "unfurl_links": False,
            },
        )
        data = r.json()
    if not data.get("ok"):
        print(f"  [mentions] post failed: {data.get('error')}")
        return None
    return data.get("ts")


def _fetch_channel_messages(
    channel_id: str, oldest_ts: str | None
) -> list[dict[str, Any]]:
    params: dict[str, str] = {"channel": channel_id, "limit": "100"}
    if oldest_ts:
        params["oldest"] = oldest_ts
    with httpx.Client(timeout=20, verify=SHARED_SSL_CONTEXT) as client:
        r = client.get(SLACK_HISTORY_URL, params=params, headers=_bot_headers())
        data = r.json()
    if not data.get("ok"):
        print(f"  [mentions] history fetch failed for {channel_id}: {data.get('error')}")
        return []
    return data.get("messages", [])


def _fetch_thread_replies(channel_id: str, parent_ts: str) -> list[dict[str, Any]]:
    with httpx.Client(timeout=20, verify=SHARED_SSL_CONTEXT) as client:
        r = client.post(
            SLACK_REPLIES_URL,
            headers=_bot_headers(),
            data={"channel": channel_id, "ts": parent_ts, "limit": "100"},
        )
        data = r.json()
    if not data.get("ok"):
        return []
    return data.get("messages", [])


# ---------------------------------------------------------------------------
# Acknowledgment text
# ---------------------------------------------------------------------------

def _llm_readback(idea_text: str) -> str:
    """One-line read-back of an idea, used in #content-briefs acknowledgment."""
    if not settings.aws_access_key_id:
        return "Got it — logged."
    sys = (
        "You are a content-pipeline bot acknowledging an idea someone tagged you on "
        "in Slack. Reply with ONE line, max 18 words, that reads the idea back in your "
        "own words so the contributor knows you actually understood it. No filler "
        "('Great idea!'), no hashtags, no emoji. Just the read-back."
    )
    try:
        from ..llm import call_messages

        text = call_messages(
            messages=[{"role": "user", "content": idea_text[:2000]}],
            max_tokens=80,
            system=sys,
            timeout=15.0,
        )
        return text.strip().strip('"')
    except Exception as exc:
        print(f"  [mentions] readback failed: {exc}")
        return "Got it — logged."


# ---------------------------------------------------------------------------
# #content-briefs handler
# ---------------------------------------------------------------------------

def _strip_bot_mention(text: str) -> str:
    return text.replace(BOT_MENTION, "").strip()


def process_briefs_mentions(state: dict[str, Any]) -> int:
    """Reply with an acknowledgment to any new bot-mentions in #content-briefs."""
    last_ts = state.get("briefs_last_ts")
    msgs = _fetch_channel_messages(BRIEFS_CHANNEL_ID, last_ts)
    if not msgs:
        return 0

    # Slack returns newest-first; process oldest-first so state advances cleanly.
    msgs.sort(key=lambda m: float(m.get("ts", "0")))

    acked = 0
    newest_seen = last_ts
    for m in msgs:
        ts = m.get("ts", "")
        if not ts:
            continue
        newest_seen = ts  # advance regardless of whether we ack

        # Skip the bot's own messages and other bots
        if m.get("user") == BOT_USER_ID or m.get("bot_id") or m.get("app_id"):
            continue
        if m.get("user") in DO_NOT_REPLY_USER_IDS:
            continue

        text = (m.get("text") or "").strip()
        if BOT_MENTION not in text:
            continue

        idea = _strip_bot_mention(text)
        if not idea:
            continue

        readback = _llm_readback(idea)
        user_id = m.get("user", "")
        reply = (
            f"<@{user_id}> {readback}\n\n"
            f":white_check_mark: Logged. I'll surface this in the next scoring run "
            f"(10:30 / 16:00 IST)."
        )
        _post_thread_reply(BRIEFS_CHANNEL_ID, ts, reply)
        print(f"  [mentions] acked brief from <@{user_id}>: {idea[:80]!r}")
        acked += 1

    if newest_seen:
        state["briefs_last_ts"] = newest_seen
    return acked


# ---------------------------------------------------------------------------
# Draft-thread handler
# ---------------------------------------------------------------------------

def _recent_drafts() -> list[dict[str, Any]]:
    """Drafts posted to Slack in the lookback window — these are the threads
    we should poll for new bot-mentions.
    """
    sql = f"""
    SELECT id, slack_ts, channel, title
    FROM drafts
    WHERE slack_ts IS NOT NULL
      AND created_at > NOW() - INTERVAL '{DRAFT_THREAD_LOOKBACK_HOURS} hours'
    ORDER BY created_at DESC
    LIMIT 50
    """
    with brain_db.connect() as conn, conn.cursor() as cur:
        cur.execute(sql)
        cols = [d.name for d in cur.description or []]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def _is_image_intent(text: str) -> bool:
    return bool(IMAGE_INTENT_RE.search(text))


def _is_rationale_intent(text: str) -> bool:
    return bool(RATIONALE_INTENT_RE.search(text))


def _throttle_ok(state: dict[str, Any], draft_id: str) -> bool:
    last = (state.get("regen_throttle") or {}).get(draft_id)
    if last is None:
        return True
    return (time.time() - float(last)) >= REGEN_COOLDOWN_S


def _stamp_throttle(state: dict[str, Any], draft_id: str) -> None:
    state.setdefault("regen_throttle", {})[draft_id] = time.time()


def _handle_image_feedback(
    draft_id: str, draft_slack_ts: str, mention_ts: str, feedback: str, user_id: str,
    state: dict[str, Any],
) -> None:
    if not _throttle_ok(state, draft_id):
        _post_thread_reply(
            CONTENT_CHANNEL_ID, mention_ts,
            f"<@{user_id}> hold on — I just regenerated this image. "
            f"Give it a few minutes before the next pass.",
        )
        return

    _post_thread_reply(
        CONTENT_CHANNEL_ID, mention_ts,
        f"<@{user_id}> on it — regenerating the image with your feedback. "
        f"Will drop the new version on the draft card thread shortly.",
    )

    result = regenerate_image_for_draft(
        draft_id=draft_id,
        channel_id=CONTENT_CHANNEL_ID,
        feedback=feedback,
    )
    if result:
        _stamp_throttle(state, draft_id)
        _post_thread_reply(
            CONTENT_CHANNEL_ID, mention_ts,
            f":white_check_mark: New image attached to the draft card above.",
        )
    else:
        _post_thread_reply(
            CONTENT_CHANNEL_ID, mention_ts,
            f":warning: Regeneration failed — check the scheduler log.",
        )


def _handle_rationale_question(
    draft_id: str, mention_ts: str, feedback: str, user_id: str,
) -> None:
    """Reviewer asked *why* we picked this topic — answer from stored data,
    don't redraft. Pulls atom_scores rationale + score components + source
    atom + topic_approvals decision so the reply reflects what the system
    actually decided, not a fresh hallucination.
    """
    with brain_db.connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                s.rationale, s.suggested_angle, s.composite,
                s.brand_fit, s.audience_resonance, s.founder_pov_credibility,
                s.trend_velocity, s.repeat_risk, s.recommended_template,
                ca.title, ca.body, ca.source, ca.source_tier,
                ta.final_angle, ta.decision_note,
                d.channel, d.angle, d.template
            FROM drafts d
            JOIN topic_approvals ta ON ta.id = d.topic_approval_id
            JOIN atom_scores s ON s.id = ta.score_id
            JOIN content_atoms ca ON ca.id = s.atom_id
            WHERE d.id = %s
            """,
            (draft_id,),
        )
        row = cur.fetchone()

    if not row:
        _post_thread_reply(
            CONTENT_CHANNEL_ID, mention_ts,
            f"<@{user_id}> couldn't find the scoring trail for this draft — "
            f"the topic_approval row may have been deleted or the draft is "
            f"older than the rationale schema. Nothing more was recorded.",
        )
        return

    (rationale, suggested_angle, composite,
     brand_fit, audience_res, founder_cred, trend_vel, repeat_risk, template_rec,
     atom_title, atom_body, source, source_tier,
     final_angle, decision_note,
     channel, angle, template) = row

    angle_used = final_angle or angle or "(none recorded)"
    template_used = template or template_rec or "(none)"

    context = (
        f"Composite score: {composite} (higher = better fit)\n"
        f"Score components: brand_fit={brand_fit}, audience_resonance={audience_res}, "
        f"founder_pov_credibility={founder_cred}, trend_velocity={trend_vel}, "
        f"repeat_risk={repeat_risk}\n"
        f"Suggested angle (scoring layer): {suggested_angle or '(none)'}\n"
        f"Final angle on this draft: {angle_used}\n"
        f"Channel: {channel}    Template: {template_used}\n"
        f"Source atom: [{source} / {source_tier}] {atom_title or '(no title)'}\n"
        f"Source body excerpt: {(atom_body or '')[:600]}\n"
        f"Approval note: {decision_note or '(none)'}\n"
        f"Stored scoring rationale: {rationale or '(empty)'}"
    )

    system = (
        "You are the Content Factory bot answering a teammate's question "
        "in Slack about WHY we picked this topic for a draft. Use the stored "
        "scoring data and source-atom context below as your only source of "
        "truth. If the stored rationale is empty or thin, say so plainly and "
        "explain what the score components reveal — do NOT invent reasons.\n\n"
        "Rules:\n"
        "- Max ~6 short lines. Plain Slack markdown. No emoji.\n"
        "- No em-dashes, en-dashes, or ellipses (per content voice rules).\n"
        "- Lead with the substance, not 'Great question'.\n"
        "- Cite the score and 1-2 component drivers when they shaped the call.\n"
        "- If you don't know something, say 'not recorded' rather than guess."
    )
    user_msg = (
        f"Stored data for this draft:\n{context}\n\n"
        f"Teammate <@{user_id}> asked: {feedback}\n\n"
        f"Write the reply."
    )

    try:
        from ..llm import call_messages
        reply = call_messages(
            messages=[{"role": "user", "content": user_msg}],
            max_tokens=400,
            system=system,
            timeout=30.0,
        ).strip()
    except Exception as exc:
        print(f"  [mentions] rationale generation failed: {exc}")
        reply = (
            "I have the scoring data but couldn't generate a reply right now. "
            "Please try again in a minute."
        )

    _post_thread_reply(CONTENT_CHANNEL_ID, mention_ts, f"<@{user_id}> {reply}")


def _handle_text_feedback(
    draft_id: str, mention_ts: str, feedback: str, user_id: str,
) -> None:
    # Look up topic_approval_id to feed the redraft path.
    with brain_db.connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT topic_approval_id, channel, angle, template "
            "FROM drafts WHERE id = %s",
            (draft_id,),
        )
        row = cur.fetchone()
    if not row:
        return
    topic_approval_id, channel, angle, template = row

    # Need atom_id for run_draft_flow.
    with brain_db.connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT s.atom_id FROM topic_approvals ta "
            "JOIN atom_scores s ON s.id = ta.score_id WHERE ta.id = %s",
            (topic_approval_id,),
        )
        srow = cur.fetchone()
    if not srow:
        return
    atom_id = srow[0]

    _post_thread_reply(
        CONTENT_CHANNEL_ID, mention_ts,
        f"<@{user_id}> on it — redrafting with your feedback. "
        f"New draft card will replace this one in #content.",
    )

    from ..drafting.run_draft import run_draft_flow
    run_draft_flow(
        atom_id=atom_id,
        angle=angle,
        channel=channel,
        template=template or "contrarian_reframe",
        topic_approval_id=topic_approval_id,
        human_redraft_note=feedback,
    )


def process_draft_thread_mentions(state: dict[str, Any]) -> int:
    """For each recent draft, scan its thread for new bot-mentions and route."""
    drafts = _recent_drafts()
    if not drafts:
        return 0

    seen_per_thread: dict[str, str] = state.get("draft_thread_last_ts") or {}
    handled = 0

    for d in drafts:
        draft_id = d["id"]
        parent_ts = d["slack_ts"]
        last_ts = seen_per_thread.get(draft_id)

        replies = _fetch_thread_replies(CONTENT_CHANNEL_ID, parent_ts)
        if not replies:
            continue

        # Skip the parent itself, advance through replies in chronological order.
        replies = sorted(
            (r for r in replies if r.get("ts") != parent_ts),
            key=lambda r: float(r.get("ts", "0")),
        )

        newest_seen = last_ts
        for r in replies:
            ts = r.get("ts", "")
            if not ts:
                continue
            if last_ts and float(ts) <= float(last_ts):
                continue
            newest_seen = ts

            # Skip bot + other-bot replies
            if r.get("user") == BOT_USER_ID or r.get("bot_id") or r.get("app_id"):
                continue
            if r.get("user") in DO_NOT_REPLY_USER_IDS:
                continue

            text = (r.get("text") or "").strip()
            if BOT_MENTION not in text:
                continue

            feedback = _strip_bot_mention(text)
            user_id = r.get("user", "")
            if not feedback:
                _post_thread_reply(
                    CONTENT_CHANNEL_ID, ts,
                    f"<@{user_id}> tagged me but I don't see any feedback in your message. "
                    f"Tell me what you'd like changed.",
                )
                handled += 1
                continue

            if _is_rationale_intent(feedback):
                # Rationale checked first — phrases like "why this topic"
                # would otherwise fall into the redraft path and trigger
                # an unwanted regeneration.
                print(f"  [mentions] rationale question on draft {draft_id[:12]}: {feedback[:80]!r}")
                _handle_rationale_question(draft_id, ts, feedback, user_id)
            elif _is_image_intent(feedback):
                print(f"  [mentions] image feedback on draft {draft_id[:12]}: {feedback[:80]!r}")
                _handle_image_feedback(
                    draft_id, parent_ts, ts, feedback, user_id, state,
                )
            else:
                print(f"  [mentions] text feedback on draft {draft_id[:12]}: {feedback[:80]!r}")
                _handle_text_feedback(draft_id, ts, feedback, user_id)
            handled += 1

        if newest_seen:
            seen_per_thread[draft_id] = newest_seen

    state["draft_thread_last_ts"] = seen_per_thread
    return handled


# ---------------------------------------------------------------------------
# Non-draft bot-posted threads in #content (surface 3)
# ---------------------------------------------------------------------------

def _fetch_bot_parents_in_channel(
    channel_id: str, lookback_hours: int
) -> list[dict[str, Any]]:
    """Top-level #content messages posted by our bot in the lookback window
    that already have at least one reply. Uses conversations.history once per
    tick — short lookback keeps call volume bounded.
    """
    oldest = str(time.time() - lookback_hours * 3600)
    with httpx.Client(timeout=20, verify=SHARED_SSL_CONTEXT) as client:
        r = client.get(
            SLACK_HISTORY_URL,
            params={"channel": channel_id, "oldest": oldest, "limit": "200"},
            headers=_bot_headers(),
        )
        data = r.json()
    if not data.get("ok"):
        print(f"  [mentions] bot-parent history fetch failed: {data.get('error')}")
        return []
    return [
        m for m in data.get("messages", [])
        if m.get("user") == BOT_USER_ID
        and (m.get("reply_count") or 0) > 0
        and m.get("ts")
    ]


def _compose_mention_reply(
    parent_text: str,
    thread_history: list[dict[str, Any]],
    mention_text: str,
    mention_user_id: str,
) -> str:
    """Ask Claude to write a substantive in-thread reply to the @-mention.

    Not an acknowledgment — the model gets the full parent + thread context
    and is expected to actually address what was said (answer the question,
    confirm the status, name what's missing, propose a next step).
    """
    history_lines: list[str] = []
    for m in thread_history[-12:]:
        who = "bot" if m.get("user") == BOT_USER_ID else f"<@{m.get('user','?')}>"
        txt = (m.get("text") or "").strip().replace(BOT_MENTION, "@bot")
        if txt:
            history_lines.append(f"{who}: {txt[:500]}")

    system = (
        "You are the Content Factory bot replying inside a Slack thread. "
        "A teammate @-tagged you. Read the parent message and the thread, then "
        "write ONE Slack reply (max 6 short lines) that answers them.\n\n"
        f"{brand.block()}\n\n"
        "How the factory works:\n"
        "- Posts come from the content calendar and from ideas dropped in Slack.\n"
        "- Anyone on the team can approve a post with a \u2705 on its card. Nothing "
        "  is published without one.\n"
        "- A card marked `needs-caption` holds the calendar text only, because "
        "  that channel has no file in `config/channels`. Someone can reply "
        "  with the final caption.\n"
        "- `regenerate_daily_packet --date YYYY-MM-DD --force` rewrites a day's "
        "  posts. You cannot run commands yourself, so say that someone needs "
        "  to run it.\n"
        "- You cannot fetch files or links, or publish anything yourself.\n\n"
        "Format:\n"
        "- Plain Slack markdown. No emoji, em dashes, en dashes or ellipses.\n"
        "- Start with the answer, not with 'Got it' or 'Thanks'.\n"
        "- If you don't know something, say so."
    )

    user_msg = (
        f"Parent message (posted by you, the bot):\n{parent_text[:2000]}\n\n"
        f"Thread so far:\n"
        f"{chr(10).join(history_lines) if history_lines else '(no earlier replies)'}\n\n"
        f"New @-mention from <@{mention_user_id}>:\n{mention_text[:1500]}\n\n"
        f"Write your reply now."
    )

    try:
        from ..llm import call_messages
        return call_messages(
            messages=[{"role": "user", "content": user_msg}],
            max_tokens=400,
            system=system,
            timeout=30.0,
        ).strip()
    except Exception as exc:
        print(f"  [mentions] reply generation failed: {exc}")
        return (
            "I saw your message but couldn't generate a reply right now — "
            "Please try again in a minute."
        )


def process_bot_thread_mentions(
    state: dict[str, Any], skip_parent_ts: set[str]
) -> int:
    """Scan recent bot-posted #content threads (outside the drafts table)
    for new @-mentions and compose a substantive Claude-powered reply each.
    """
    parents = _fetch_bot_parents_in_channel(
        CONTENT_CHANNEL_ID, lookback_hours=BOT_THREAD_LOOKBACK_HOURS
    )
    if not parents:
        return 0

    seen_per_thread: dict[str, str] = state.get("bot_thread_last_ts") or {}
    handled = 0

    for parent in parents:
        parent_ts = parent["ts"]
        if parent_ts in skip_parent_ts:
            continue  # covered by process_draft_thread_mentions
        parent_text = (parent.get("text") or "").strip()

        last_ts = seen_per_thread.get(parent_ts)
        replies = _fetch_thread_replies(CONTENT_CHANNEL_ID, parent_ts)
        if not replies:
            continue

        thread_sorted = sorted(
            (r for r in replies if r.get("ts") != parent_ts),
            key=lambda r: float(r.get("ts", "0")),
        )

        newest_seen = last_ts
        for r in thread_sorted:
            ts = r.get("ts", "")
            if not ts:
                continue
            if last_ts and float(ts) <= float(last_ts):
                continue
            newest_seen = ts

            if r.get("user") == BOT_USER_ID or r.get("bot_id") or r.get("app_id"):
                continue
            if r.get("user") in DO_NOT_REPLY_USER_IDS:
                continue

            text = (r.get("text") or "").strip()
            if BOT_MENTION not in text:
                continue

            mention_text = _strip_bot_mention(text)
            user_id = r.get("user", "")
            if not mention_text:
                _post_thread_reply(
                    CONTENT_CHANNEL_ID, ts,
                    f"<@{user_id}> you tagged me but didn't say anything — "
                    f"what did you want me to do?",
                )
                handled += 1
                continue

            reply_text = _compose_mention_reply(
                parent_text=parent_text,
                thread_history=thread_sorted,
                mention_text=mention_text,
                mention_user_id=user_id,
            )
            _post_thread_reply(
                CONTENT_CHANNEL_ID, ts, f"<@{user_id}> {reply_text}"
            )
            print(
                f"  [mentions] answered bot-thread mention from <@{user_id}>: "
                f"{mention_text[:80]!r}"
            )
            handled += 1

        if newest_seen:
            seen_per_thread[parent_ts] = newest_seen

    state["bot_thread_last_ts"] = seen_per_thread
    return handled


# ---------------------------------------------------------------------------
# Top-level + follow-up user mentions in #content (surface 4)
# ---------------------------------------------------------------------------

def process_content_user_mentions(state: dict[str, Any]) -> int:
    """Top-level user @-mentions in #content plus follow-ups in any
    user-posted #content thread we've already engaged with.

    Mirror of process_bot_thread_mentions but rooted at user-posted parents.
    """
    handled = 0

    # --- Top-level scan ----------------------------------------------------
    last_ts = state.get("content_user_top_last_ts")
    msgs = _fetch_channel_messages(CONTENT_CHANNEL_ID, last_ts)
    msgs.sort(key=lambda m: float(m.get("ts", "0")))

    newest_seen = last_ts
    for m in msgs:
        ts = m.get("ts", "")
        if not ts:
            continue
        newest_seen = ts

        if m.get("user") == BOT_USER_ID or m.get("bot_id") or m.get("app_id"):
            continue
        if m.get("user") in DO_NOT_REPLY_USER_IDS:
            continue
        # Top-level only — thread replies are handled by the follow-up scan
        # below (or by surfaces 2/3 if the parent is bot-posted).
        if m.get("thread_ts") and m.get("thread_ts") != ts:
            continue

        text = (m.get("text") or "").strip()
        if BOT_MENTION not in text:
            continue

        mention_text = _strip_bot_mention(text)
        user_id = m.get("user", "")
        if not mention_text:
            _post_thread_reply(
                CONTENT_CHANNEL_ID, ts,
                f"<@{user_id}> you tagged me but didn't say anything — "
                f"what did you want me to do?",
            )
            handled += 1
            continue

        reply_text = _compose_mention_reply(
            parent_text=text,
            thread_history=[],
            mention_text=mention_text,
            mention_user_id=user_id,
        )
        _post_thread_reply(
            CONTENT_CHANNEL_ID, ts, f"<@{user_id}> {reply_text}"
        )
        # Track parent so any follow-up @-mentions in this thread get answered.
        state.setdefault("content_user_thread_last_ts", {})[ts] = ts
        print(
            f"  [mentions] answered top-level #content mention from "
            f"<@{user_id}>: {mention_text[:80]!r}"
        )
        handled += 1

    if newest_seen:
        state["content_user_top_last_ts"] = newest_seen

    # --- Thread follow-up scan --------------------------------------------
    tracked: dict[str, str] = dict(state.get("content_user_thread_last_ts") or {})
    cutoff = time.time() - DRAFT_THREAD_LOOKBACK_HOURS * 3600
    # GC parents older than the lookback so the dict can't grow unbounded.
    tracked = {p: t for p, t in tracked.items() if float(p) >= cutoff}

    for parent_ts, last_thread_ts in list(tracked.items()):
        replies = _fetch_thread_replies(CONTENT_CHANNEL_ID, parent_ts)
        if not replies:
            continue

        parent_msg = next((r for r in replies if r.get("ts") == parent_ts), None)
        parent_text = (parent_msg.get("text") or "").strip() if parent_msg else ""

        thread_sorted = sorted(
            (r for r in replies if r.get("ts") != parent_ts),
            key=lambda r: float(r.get("ts", "0")),
        )

        newest = last_thread_ts
        for r in thread_sorted:
            ts = r.get("ts", "")
            if not ts:
                continue
            if last_thread_ts and float(ts) <= float(last_thread_ts):
                continue
            newest = ts

            if r.get("user") == BOT_USER_ID or r.get("bot_id") or r.get("app_id"):
                continue
            if r.get("user") in DO_NOT_REPLY_USER_IDS:
                continue

            text = (r.get("text") or "").strip()
            if BOT_MENTION not in text:
                continue

            mention_text = _strip_bot_mention(text)
            user_id = r.get("user", "")
            if not mention_text:
                _post_thread_reply(
                    CONTENT_CHANNEL_ID, ts,
                    f"<@{user_id}> you tagged me but didn't say anything — "
                    f"what did you want me to do?",
                )
                handled += 1
                continue

            reply_text = _compose_mention_reply(
                parent_text=parent_text,
                thread_history=thread_sorted,
                mention_text=mention_text,
                mention_user_id=user_id,
            )
            _post_thread_reply(
                CONTENT_CHANNEL_ID, ts, f"<@{user_id}> {reply_text}"
            )
            print(
                f"  [mentions] answered user-thread mention from "
                f"<@{user_id}>: {mention_text[:80]!r}"
            )
            handled += 1

        tracked[parent_ts] = newest or last_thread_ts

    state["content_user_thread_last_ts"] = tracked
    return handled


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_once() -> None:
    if not settings.slack_bot_token:
        print("[mentions] SLACK_BOT_TOKEN not set — skipping")
        return

    state = _load_state()

    # First run: initialize cursors to "now" so we don't ack the entire
    # backlog on first boot. Draft threads have their own per-draft cursors
    # and naturally start empty.
    now_ts = str(datetime.now(tz=timezone.utc).timestamp())
    if "briefs_last_ts" not in state:
        state["briefs_last_ts"] = now_ts
    if "content_user_top_last_ts" not in state:
        state["content_user_top_last_ts"] = now_ts

    try:
        n_briefs = process_briefs_mentions(state)
    except Exception as exc:
        print(f"[mentions] briefs handler error: {exc}")
        n_briefs = 0

    try:
        n_drafts = process_draft_thread_mentions(state)
    except Exception as exc:
        print(f"[mentions] draft-thread handler error: {exc}")
        n_drafts = 0

    # Non-draft bot-posted threads (consent briefs, kickoff posts, etc.)
    # need their own scan because _recent_drafts() only surfaces threads
    # tracked in the drafts table. Pass the draft parent_ts set so we
    # don't double-handle a thread that's already in the draft branch.
    try:
        draft_parent_set = {
            d["slack_ts"] for d in _recent_drafts() if d.get("slack_ts")
        }
        n_bot_threads = process_bot_thread_mentions(state, draft_parent_set)
    except Exception as exc:
        print(f"[mentions] bot-thread handler error: {exc}")
        n_bot_threads = 0

    try:
        n_user_top = process_content_user_mentions(state)
    except Exception as exc:
        print(f"[mentions] content user-mention handler error: {exc}")
        n_user_top = 0

    _save_state(state)

    if n_briefs or n_drafts or n_bot_threads or n_user_top:
        print(
            f"[mentions] handled {n_briefs} brief mention(s), "
            f"{n_drafts} draft-thread mention(s), "
            f"{n_bot_threads} bot-thread mention(s), "
            f"{n_user_top} content-user mention(s)"
        )


if __name__ == "__main__":
    run_once()
